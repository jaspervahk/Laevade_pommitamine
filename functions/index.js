/**
 * Firebase Cloud Functions for Battleship Bot
 * 
 * This implements the MCMC-based bot algorithm server-side for consistent
 * performance across all devices (mobile and desktop).
 */

const functions = require("firebase-functions");
const admin = require("firebase-admin");
// Version: 2.2.0 - Added smart state recovery for faster MCMC

admin.initializeApp();

// ============================================================
// Admin Configuration - Replace YOUR_ADMIN_EMAIL before deploying
// Or set via: firebase functions:config:set admin.email="your@email.com"
// ============================================================
const ADMIN_EMAIL = (functions.config().admin && functions.config().admin.email) || 'YOUR_ADMIN_EMAIL';

// ============================================================
// Configuration
// ============================================================
const CONFIG = {
    gridWidth: 10,
    gridHeight: 10,
    shipSizes: [4, 3, 3, 2, 2, 2, 1, 1, 1, 1],
    minSamples: 2000, // Target sample count (can reach this with warm cache)
    maxSamplingTime: 3000, // 3 seconds max for sampling per move
    maxInitTime: 5000, // 5 seconds max for MCMC initialization
    burnInSteps: 500, // Burn-in steps to match Python
    maxInitAttempts: 20000, // Max initialization attempts to match Python
    mcmcSpacing: 10,
};

// ============================================================
// Global Bot Cache - Persists between Cloud Function invocations on warm instances
// This mimics Python's behavior where samples are reused between moves
// ============================================================
const BOT_CACHE = new Map(); // userId -> { bot: MCMCBot, lastAccess: timestamp }
const BOT_CACHE_MAX_SIZE = 25; // Max bots to cache (reduced to prevent memory issues)
const BOT_CACHE_TTL = 5 * 60 * 1000; // 5 minutes TTL (reduced for faster cleanup)

function getCachedBot(gameId) {
    const cached = BOT_CACHE.get(gameId);
    if (cached) {
        cached.lastAccess = Date.now();
        return cached.bot;
    }
    return null;
}

function setCachedBot(gameId, bot) {
    // Clean up old entries if cache is full
    if (BOT_CACHE.size >= BOT_CACHE_MAX_SIZE) {
        const now = Date.now();
        // Remove expired entries
        for (const [id, entry] of BOT_CACHE.entries()) {
            if (now - entry.lastAccess > BOT_CACHE_TTL) {
                BOT_CACHE.delete(id);
            }
        }
        // If still full, remove oldest
        if (BOT_CACHE.size >= BOT_CACHE_MAX_SIZE) {
            let oldestId = null;
            let oldestTime = Infinity;
            for (const [id, entry] of BOT_CACHE.entries()) {
                if (entry.lastAccess < oldestTime) {
                    oldestTime = entry.lastAccess;
                    oldestId = id;
                }
            }
            if (oldestId) BOT_CACHE.delete(oldestId);
        }
    }
    BOT_CACHE.set(gameId, { bot, lastAccess: Date.now() });
}

function clearCachedBot(gameId) {
    BOT_CACHE.delete(gameId);
}

// ============================================================
// Utility Functions
// ============================================================
function coordKey(r, c) {
    return `${r},${c}`;
}

function parseKey(key) {
    const [r, c] = key.split(",").map(Number);
    return [r, c];
}

// Comprehensive player ship validation (anti-cheat)
function validatePlayerShips(playerShips) {
    // Check total cells match expected fleet
    const totalCells = playerShips.reduce((sum, ship) => sum + (ship.cells?.length || 0), 0);
    const expectedCells = CONFIG.shipSizes.reduce((sum, size) => sum + size, 0);
    if (totalCells !== expectedCells) {
        return "Invalid ship configuration: wrong total cells.";
    }
    
    // Check ship sizes match expected fleet
    const expectedSizes = [...CONFIG.shipSizes].sort((a, b) => b - a);
    const actualSizes = playerShips.map(s => s.cells?.length || 0).sort((a, b) => b - a);
    if (JSON.stringify(expectedSizes) !== JSON.stringify(actualSizes)) {
        return "Invalid ship configuration: wrong ship sizes.";
    }
    
    const allOccupied = new Set();
    
    for (const ship of playerShips) {
        if (!ship.cells || !Array.isArray(ship.cells) || ship.cells.length === 0) {
            return "Invalid ship configuration: empty ship.";
        }
        
        // Check each cell is valid and within bounds
        const shipCells = [];
        for (const cell of ship.cells) {
            if (typeof cell !== 'string' || !cell.includes(',')) {
                return "Invalid ship configuration: invalid cell format.";
            }
            const [r, c] = parseKey(cell);
            if (isNaN(r) || isNaN(c) || r < 0 || r >= CONFIG.gridHeight || c < 0 || c >= CONFIG.gridWidth) {
                return "Invalid ship configuration: cell out of bounds.";
            }
            // Check no overlap with other ships
            if (allOccupied.has(cell)) {
                return "Invalid ship configuration: overlapping ships.";
            }
            allOccupied.add(cell);
            shipCells.push([r, c]);
        }
        
        // Check ship is contiguous (all cells connected horizontally or vertically)
        if (shipCells.length > 1) {
            // Sort cells to check contiguity
            const isHorizontal = shipCells.every(([r, _]) => r === shipCells[0][0]);
            const isVertical = shipCells.every(([_, c]) => c === shipCells[0][1]);
            
            if (!isHorizontal && !isVertical) {
                return "Invalid ship configuration: ship not in a straight line.";
            }
            
            // Check cells are consecutive
            if (isHorizontal) {
                const sortedCols = shipCells.map(([_, c]) => c).sort((a, b) => a - b);
                for (let i = 1; i < sortedCols.length; i++) {
                    if (sortedCols[i] !== sortedCols[i-1] + 1) {
                        return "Invalid ship configuration: ship has gaps.";
                    }
                }
            } else {
                const sortedRows = shipCells.map(([r, _]) => r).sort((a, b) => a - b);
                for (let i = 1; i < sortedRows.length; i++) {
                    if (sortedRows[i] !== sortedRows[i-1] + 1) {
                        return "Invalid ship configuration: ship has gaps.";
                    }
                }
            }
        }
    }
    
    // Check no diagonal adjacency between different ships
    for (const ship of playerShips) {
        for (const cell of ship.cells) {
            const [r, c] = parseKey(cell);
            // Check diagonal neighbors
            for (const [dr, dc] of [[-1, -1], [-1, 1], [1, -1], [1, 1]]) {
                const diagKey = coordKey(r + dr, c + dc);
                // If diagonal cell is occupied but not by this ship, it's invalid
                if (allOccupied.has(diagKey) && !ship.cells.includes(diagKey)) {
                    return "Invalid ship configuration: ships touch diagonally.";
                }
            }
        }
    }
    
    return null; // Valid
}

function cloneSet(s) {
    return new Set(s);
}

function shuffleInPlace(arr) {
    for (let i = arr.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    return arr;
}

function getShipComponents(occupied) {
    const visited = new Set();
    const components = [];
    for (const cell of occupied) {
        if (visited.has(cell)) continue;
        const stack = [cell];
        const comp = new Set();
        while (stack.length) {
            const cur = stack.pop();
            if (visited.has(cur)) continue;
            visited.add(cur);
            comp.add(cur);
            const [r, c] = parseKey(cur);
            for (const [dr, dc] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
                const key = coordKey(r + dr, c + dc);
                if (occupied.has(key) && !visited.has(key)) {
                    stack.push(key);
                }
            }
        }
        components.push(comp);
    }
    return components;
}

// ============================================================
// ShipPlacement Class
// ============================================================
class ShipPlacement {
    constructor(shipId, length, horizontal, anchor) {
        this.ship_id = shipId;
        this.length = length;
        this.horizontal = horizontal;
        this.anchor = anchor; // [row, col]
    }

    cells() {
        const [r0, c0] = this.anchor;
        const cells = new Set();
        for (let i = 0; i < this.length; i++) {
            const r = this.horizontal ? r0 : r0 + i;
            const c = this.horizontal ? c0 + i : c0;
            cells.add(coordKey(r, c));
        }
        return cells;
    }

    static fromCells(shipId, cells) {
        if (!cells || cells.size === 0) return null;
        if (cells.size === 1) {
            const only = cells.values().next().value;
            const [r, c] = parseKey(only);
            return new ShipPlacement(shipId, 1, true, [r, c]);
        }

        const coords = Array.from(cells).map(parseKey);
        const rows = [...new Set(coords.map(([r]) => r))].sort((a, b) => a - b);
        const cols = [...new Set(coords.map(([, c]) => c))].sort((a, b) => a - b);

        if (rows.length === 1) {
            const row = rows[0];
            const colsSorted = coords.map(([, c]) => c).sort((a, b) => a - b);
            const contiguous = colsSorted.every((c, i) => i === 0 || c - colsSorted[i - 1] === 1);
            if (contiguous) {
                return new ShipPlacement(shipId, cells.size, true, [row, colsSorted[0]]);
            }
        }

        if (cols.length === 1) {
            const col = cols[0];
            const rowsSorted = coords.map(([r]) => r).sort((a, b) => a - b);
            const contiguous = rowsSorted.every((r, i) => i === 0 || r - rowsSorted[i - 1] === 1);
            if (contiguous) {
                return new ShipPlacement(shipId, cells.size, false, [rowsSorted[0], col]);
            }
        }

        return null;
    }
}

// ============================================================
// BoardState Class
// ============================================================
class BoardState {
    constructor(width, height, ships) {
        this.width = width;
        this.height = height;
        this.ships = new Map(ships);
        this.occupied = new Set();
        this.blocked = new Set();
        this.cell_to_ship = new Map();
        this.recomputeMaps();
    }

    copy() {
        return new BoardState(this.width, this.height, this.ships);
    }

    recomputeMaps() {
        this.occupied.clear();
        this.blocked.clear();
        this.cell_to_ship.clear();

        for (const [shipId, ship] of this.ships.entries()) {
            for (const cell of ship.cells()) {
                this.occupied.add(cell);
                this.cell_to_ship.set(cell, shipId);
            }
        }

        for (const cell of this.occupied) {
            const [r, c] = parseKey(cell);
            for (let dr = -1; dr <= 1; dr++) {
                for (let dc = -1; dc <= 1; dc++) {
                    if (dr === 0 && dc === 0) continue;
                    const nr = r + dr;
                    const nc = c + dc;
                    if (nr >= 0 && nr < this.height && nc >= 0 && nc < this.width) {
                        const key = coordKey(nr, nc);
                        if (!this.occupied.has(key)) {
                            this.blocked.add(key);
                        }
                    }
                }
            }
        }
    }

    removeShip(shipId) {
        const ship = this.ships.get(shipId);
        this.ships.delete(shipId);
        this.recomputeMaps();
        return ship;
    }

    placeShip(ship) {
        this.ships.set(ship.ship_id, ship);
        this.recomputeMaps();
    }
}

// ============================================================
// MCMCConstraints Class
// ============================================================
class MCMCConstraints {
    constructor({ hits, misses, sunkSizes, remainingSizes, sunkCells }) {
        this.hits = new Set(hits);
        this.misses = new Set(misses);
        this.sunk_sizes = [...sunkSizes];
        this.remaining_sizes = [...remainingSizes];
        this.sunk_cells = sunkCells ? new Set(sunkCells) : new Set();
        this.unsunk_hits = new Set([...this.hits].filter((h) => !this.sunk_cells.has(h)));
    }

    get full_fleet() {
        return [...this.remaining_sizes, ...this.sunk_sizes];
    }

    get sunk_counts() {
        const counts = new Map();
        for (const size of this.sunk_sizes) {
            counts.set(size, (counts.get(size) || 0) + 1);
        }
        return counts;
    }
}

// ============================================================
// Board Class (for sampling)
// ============================================================
class Board {
    constructor(width, height) {
        this.width = width;
        this.height = height;
        this.occupied = new Set();
        this.blocked = new Set();
    }

    clone() {
        const b = new Board(this.width, this.height);
        b.occupied = cloneSet(this.occupied);
        b.blocked = cloneSet(this.blocked);
        return b;
    }

    canPlace(position) {
        const cells = position.cells();
        for (const cell of cells) {
            const [r, c] = parseKey(cell);
            if (r < 0 || r >= this.height || c < 0 || c >= this.width) return false;
            if (this.occupied.has(cell) || this.blocked.has(cell)) return false;
        }
        return true;
    }

    place(position) {
        if (!this.canPlace(position)) {
            throw new Error(`Cannot place ship at ${position.anchor}`);
        }
        const cells = position.cells();
        this.occupied = new Set([...this.occupied, ...cells]);
        for (const cell of cells) {
            const [r, c] = parseKey(cell);
            for (let dr = -1; dr <= 1; dr++) {
                for (let dc = -1; dc <= 1; dc++) {
                    if (dr === 0 && dc === 0) continue;
                    const nr = r + dr;
                    const nc = c + dc;
                    if (nr >= 0 && nr < this.height && nc >= 0 && nc < this.width) {
                        const key = coordKey(nr, nc);
                        if (!cells.has(key)) {
                            this.blocked.add(key);
                        }
                    }
                }
            }
        }
    }

    getOccupiedCells() {
        return cloneSet(this.occupied);
    }
}

// ============================================================
// PlacementEnumerator Class
// ============================================================
class PlacementEnumerator {
    enumerate(board, shipLength) {
        const placements = [];
        for (let r = 0; r < board.height; r++) {
            for (let c = 0; c < board.width; c++) {
                for (const horizontal of [true, false]) {
                    const position = new ShipPlacement(-1, shipLength, horizontal, [r, c]);
                    if (board.canPlace(position)) {
                        placements.push(position);
                    }
                }
            }
        }
        return placements;
    }
}

// ============================================================
// ImportanceSampler Class
// ============================================================
class ImportanceSampler {
    constructor(width, height, fleet) {
        this.width = width;
        this.height = height;
        this.fleet = [...fleet].sort((a, b) => b - a);
        this.enumerator = new PlacementEnumerator();
    }

    sample() {
        const board = new Board(this.width, this.height);
        for (const shipLength of this.fleet) {
            const placements = this.enumerator.enumerate(board, shipLength);
            if (placements.length === 0) {
                return null;
            }
            const chosen = placements[Math.floor(Math.random() * placements.length)];
            board.place(chosen);
        }
        return board;
    }
}

// ============================================================
// MidgameMCMCSampler Class
// ============================================================
class MidgameMCMCSampler {
    constructor(width, height, constraints) {
        this.width = width;
        this.height = height;
        this.constraints = constraints;
        this.move_probs = {
            remove_reinsert: 0.3,
            slide: 0.2,
            rotate: 0.1,
            reshape_hits: 0.2,
            swap_hit_ships: 0.2
        };
        this._move_keys = Object.keys(this.move_probs);
        this._move_weights = this._move_keys.map((k) => this.move_probs[k]);
        this.state = null;
    }

    initialize(initialState) {
        if (!this.isStateValid(initialState)) {
            throw new Error("Initial state is not valid for current constraints");
        }
        this.state = initialState;
    }

    initializeWithSIS(maxAttempts = 10000) {
        const hasSunkShips = this.constraints.sunk_sizes.length > 0 &&
            this.constraints.hits.size >= this.constraints.sunk_sizes.reduce((a, b) => a + b, 0);
        const hasHitsToCover = this.constraints.hits.size > 0;

        if (hasSunkShips || hasHitsToCover) {
            try {
                const state = this._tryPlaceSunkShipsFirst();
                if (state && this.isStateValid(state)) {
                    this.state = state;
                    return;
                }
            } catch (err) {
                // Fall through to SIS initialization
            }
        }

        const sampler = new ImportanceSampler(this.width, this.height, this.constraints.full_fleet);
        let attempts = 0;

        while (attempts < maxAttempts) {
            attempts += 1;
            const board = sampler.sample();
            if (!board) continue;
            const occupied = board.getOccupiedCells();
            const state = this._boardFromOccupied(occupied);
            if (state && this.isStateValid(state)) {
                this.state = state;
                return;
            }
        }

        if (this.constraints.sunk_sizes.length > 0 &&
            this.constraints.hits.size > this.constraints.sunk_sizes.reduce((a, b) => a + b, 0)) {
            throw new Error("Failed to initialize MCMC (constraints too restrictive)");
        }
        throw new Error("Failed to initialize MCMC with a consistent board");
    }

    // Smart initialization - uses constraint-based approach for mid-game states
    initializeWithSISWithTimeout(maxAttempts = 10000, timeoutMs = 5000) {
        const startTime = Date.now();
        
        // For mid-game states, try constraint-based initialization first (much more likely to succeed)
        if (this.constraints.hits.size > 0 || this.constraints.sunk_cells.size > 0) {
            const constraintResult = this._initializeFromConstraints(timeoutMs);
            if (constraintResult) {
                console.log(`MCMC initialized via constraints in ${Date.now() - startTime}ms`);
                return;
            }
        }
        
        // Fall back to random SIS (works well for initial state)
        const sampler = new ImportanceSampler(this.width, this.height, this.constraints.full_fleet);
        let attempts = 0;

        while (attempts < maxAttempts) {
            if (Date.now() - startTime > timeoutMs) {
                throw new Error(`MCMC initialization timed out after ${attempts} attempts`);
            }
            
            attempts += 1;
            const board = sampler.sample();
            if (!board) continue;
            const occupied = board.getOccupiedCells();
            const state = this._boardFromOccupied(occupied);
            if (state && this.isStateValid(state)) {
                this.state = state;
                console.log(`MCMC initialized via SIS in ${attempts} attempts, ${Date.now() - startTime}ms`);
                return;
            }
        }

        throw new Error(`Failed to initialize MCMC after ${maxAttempts} attempts`);
    }
    
    // Constraint-based initialization: construct a valid board from known constraints
    _initializeFromConstraints(timeoutMs) {
        const startTime = Date.now();
        const maxAttempts = 1000;
        
        for (let attempt = 0; attempt < maxAttempts; attempt++) {
            if (Date.now() - startTime > timeoutMs) return null;
            
            const result = this._tryBuildValidBoard();
            if (result) {
                this.state = result;
                return true;
            }
        }
        return null;
    }
    
    // Try to construct a valid board by placing ships through hits
    _tryBuildValidBoard() {
        const occupied = new Set();
        const blocked = new Set();
        const ships = new Map();
        let shipId = 0;
        
        const isValidCell = (r, c) => r >= 0 && r < this.height && c >= 0 && c < this.width;
        
        const canPlace = (cells) => {
            for (const cell of cells) {
                const [r, c] = parseKey(cell);
                if (!isValidCell(r, c)) return false;
                if (occupied.has(cell)) return false;
                if (blocked.has(cell)) return false;
                if (this.constraints.misses.has(cell)) return false;
            }
            return true;
        };
        
        const placeShip = (cells, id) => {
            const cellList = [...cells];
            const anchor = parseKey(cellList[0]);
            const horizontal = cellList.length === 1 || 
                (parseKey(cellList[0])[0] === parseKey(cellList[1])[0]);
            const placement = new ShipPlacement(id, cellList.length, horizontal, anchor);
            ships.set(id, placement);
            
            for (const cell of cells) {
                occupied.add(cell);
                const [r, c] = parseKey(cell);
                for (const [dr, dc] of [[-1,-1],[-1,1],[1,-1],[1,1]]) {
                    const nr = r + dr, nc = c + dc;
                    if (isValidCell(nr, nc)) blocked.add(coordKey(nr, nc));
                }
            }
        };
        
        // 1. Place sunk ships
        const sunkShipCells = this._groupSunkCells();
        for (const cells of sunkShipCells) {
            if (!canPlace(cells)) return null;
            placeShip(cells, shipId++);
        }
        
        // 2. Get unsunk hits and remaining sizes
        const unsunkHits = [...this.constraints.unsunk_hits];
        const remainingSizes = [...this.constraints.remaining_sizes].sort((a, b) => b - a);
        
        // 3. Place ships through unsunk hits
        const hitsCovered = new Set();
        for (const hit of unsunkHits) {
            if (hitsCovered.has(hit)) continue;
            
            let placed = false;
            for (let sizeIdx = 0; sizeIdx < remainingSizes.length; sizeIdx++) {
                const size = remainingSizes[sizeIdx];
                const placements = this._getPlacementsThroughCell(hit, size, occupied, blocked);
                if (placements.length > 0) {
                    const cells = placements[Math.floor(Math.random() * placements.length)];
                    placeShip(cells, shipId++);
                    remainingSizes.splice(sizeIdx, 1);
                    for (const cell of cells) {
                        if (this.constraints.hits.has(cell)) hitsCovered.add(cell);
                    }
                    placed = true;
                    break;
                }
            }
            if (!placed) return null;
        }
        
        // 4. Place remaining ships randomly
        for (const size of remainingSizes) {
            const placements = this._getAllValidPlacements(size, occupied, blocked);
            if (placements.length === 0) return null;
            const cells = placements[Math.floor(Math.random() * placements.length)];
            placeShip(cells, shipId++);
        }
        
        // 5. Validate
        const board = new BoardState(this.width, this.height, ships);
        if (this.isStateValid(board)) {
            return board;
        }
        return null;
    }
    
    _groupSunkCells() {
        const sunkCells = [...this.constraints.sunk_cells];
        if (sunkCells.length === 0) return [];
        
        const visited = new Set();
        const groups = [];
        
        for (const cell of sunkCells) {
            if (visited.has(cell)) continue;
            
            const group = [];
            const queue = [cell];
            while (queue.length > 0) {
                const current = queue.shift();
                if (visited.has(current)) continue;
                if (!this.constraints.sunk_cells.has(current)) continue;
                
                visited.add(current);
                group.push(current);
                
                const [r, c] = parseKey(current);
                for (const [dr, dc] of [[0,1],[0,-1],[1,0],[-1,0]]) {
                    const neighbor = coordKey(r + dr, c + dc);
                    if (!visited.has(neighbor) && this.constraints.sunk_cells.has(neighbor)) {
                        queue.push(neighbor);
                    }
                }
            }
            if (group.length > 0) groups.push(group);
        }
        return groups;
    }
    
    _getPlacementsThroughCell(cell, size, occupied, blocked) {
        const [r, c] = parseKey(cell);
        const placements = [];
        
        // Horizontal
        for (let startC = c - size + 1; startC <= c; startC++) {
            const cells = [];
            let valid = true;
            for (let i = 0; i < size; i++) {
                const nc = startC + i;
                if (nc < 0 || nc >= this.width) { valid = false; break; }
                const key = coordKey(r, nc);
                if (occupied.has(key) || blocked.has(key) || this.constraints.misses.has(key)) {
                    valid = false; break;
                }
                cells.push(key);
            }
            if (valid && cells.includes(cell)) placements.push(cells);
        }
        
        // Vertical
        for (let startR = r - size + 1; startR <= r; startR++) {
            const cells = [];
            let valid = true;
            for (let i = 0; i < size; i++) {
                const nr = startR + i;
                if (nr < 0 || nr >= this.height) { valid = false; break; }
                const key = coordKey(nr, c);
                if (occupied.has(key) || blocked.has(key) || this.constraints.misses.has(key)) {
                    valid = false; break;
                }
                cells.push(key);
            }
            if (valid && cells.includes(cell)) placements.push(cells);
        }
        
        return placements;
    }
    
    _getAllValidPlacements(size, occupied, blocked) {
        const placements = [];
        
        // Horizontal
        for (let r = 0; r < this.height; r++) {
            for (let c = 0; c <= this.width - size; c++) {
                const cells = [];
                let valid = true;
                for (let i = 0; i < size; i++) {
                    const key = coordKey(r, c + i);
                    if (occupied.has(key) || blocked.has(key) || this.constraints.misses.has(key)) {
                        valid = false; break;
                    }
                    cells.push(key);
                }
                if (valid) {
                    for (const key of cells) {
                        const [cr, cc] = parseKey(key);
                        for (const [dr, dc] of [[0,1],[0,-1],[1,0],[-1,0]]) {
                            const nr = cr + dr, nc = cc + dc;
                            if (nr >= 0 && nr < this.height && nc >= 0 && nc < this.width) {
                                const nkey = coordKey(nr, nc);
                                if (occupied.has(nkey) && !cells.includes(nkey)) {
                                    valid = false; break;
                                }
                            }
                        }
                        if (!valid) break;
                    }
                }
                if (valid) placements.push(cells);
            }
        }
        
        // Vertical
        for (let r = 0; r <= this.height - size; r++) {
            for (let c = 0; c < this.width; c++) {
                const cells = [];
                let valid = true;
                for (let i = 0; i < size; i++) {
                    const key = coordKey(r + i, c);
                    if (occupied.has(key) || blocked.has(key) || this.constraints.misses.has(key)) {
                        valid = false; break;
                    }
                    cells.push(key);
                }
                if (valid) {
                    for (const key of cells) {
                        const [cr, cc] = parseKey(key);
                        for (const [dr, dc] of [[0,1],[0,-1],[1,0],[-1,0]]) {
                            const nr = cr + dr, nc = cc + dc;
                            if (nr >= 0 && nr < this.height && nc >= 0 && nc < this.width) {
                                const nkey = coordKey(nr, nc);
                                if (occupied.has(nkey) && !cells.includes(nkey)) {
                                    valid = false; break;
                                }
                            }
                        }
                        if (!valid) break;
                    }
                }
                if (valid) placements.push(cells);
            }
        }
        
        return placements;
    }

    // Burn-in with timeout
    burnInWithTimeout(nSteps, timeoutMs = 2000) {
        const startTime = Date.now();
        for (let i = 0; i < nSteps; i++) {
            if (Date.now() - startTime > timeoutMs) {
                console.log(`Burn-in stopped after ${i} steps (timeout)`);
                return;
            }
            this.step();
        }
    }

    _tryPlaceSunkShipsFirst() {
        const sunkCellsToUse = this.constraints.sunk_cells.size > 0 ? this.constraints.sunk_cells : this.constraints.hits;
        const sunkComponents = this._getShipComponents(sunkCellsToUse);

        const sunkCounts = this.constraints.sunk_counts;
        const matchedComponents = [];

        const sizes = [...sunkCounts.keys()].sort((a, b) => b - a);
        for (const size of sizes) {
            const needed = sunkCounts.get(size);
            for (let i = 0; i < needed; i++) {
                let found = false;
                for (let j = 0; j < sunkComponents.length; j++) {
                    const comp = sunkComponents[j];
                    if (comp.size === size && this._isValidShipLine(comp)) {
                        matchedComponents.push([size, comp]);
                        sunkComponents.splice(j, 1);
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    // allow fallback
                }
            }
        }

        if (matchedComponents.length !== this.constraints.sunk_sizes.length) {
            return null;
        }

        const placedShips = new Map();
        let shipId = 0;
        for (const [, comp] of matchedComponents) {
            const placement = ShipPlacement.fromCells(shipId, comp);
            if (!placement) return null;
            placedShips.set(shipId, placement);
            shipId += 1;
        }

        const occupiedBySunk = new Set();
        const blockedBySunk = new Set();
        for (const ship of placedShips.values()) {
            for (const cell of ship.cells()) {
                occupiedBySunk.add(cell);
            }
        }
        for (const cell of occupiedBySunk) {
            const [r, c] = parseKey(cell);
            for (let dr = -1; dr <= 1; dr++) {
                for (let dc = -1; dc <= 1; dc++) {
                    if (dr === 0 && dc === 0) continue;
                    const nr = r + dr;
                    const nc = c + dc;
                    if (nr >= 0 && nr < this.height && nc >= 0 && nc < this.width) {
                        const key = coordKey(nr, nc);
                        if (!occupiedBySunk.has(key)) {
                            blockedBySunk.add(key);
                        }
                    }
                }
            }
        }

        const unsunkHits = this.constraints.unsunk_hits;
        if (this.constraints.remaining_sizes.length === 0) {
            if (unsunkHits.size === 0) {
                const state = this._boardFromOccupied(occupiedBySunk);
                if (state && this.isStateValid(state)) return state;
            }
            return null;
        }

        let unsunkComponents = [];
        if (unsunkHits.size > 0) {
            unsunkComponents = this._getShipComponents(unsunkHits);
            const maxComponent = Math.max(...unsunkComponents.map((c) => c.size));
            if (!this.constraints.remaining_sizes.some((s) => s > maxComponent)) {
                return null;
            }
        }

        const forbiddenBase = new Set([...occupiedBySunk, ...blockedBySunk, ...this.constraints.misses]);
        const numSunkShips = placedShips.size;

        for (let attempt = 0; attempt < 10000; attempt++) {
            const placedHitShips = new Map();
            const remainingForFree = [...this.constraints.remaining_sizes];
            const occupiedByHit = new Set();
            const blockedByHit = new Set();
            let success = true;
            let hitShipId = numSunkShips;

            const shuffledComponents = [...unsunkComponents];
            shuffleInPlace(shuffledComponents);

            for (const comp of shuffledComponents) {
                const compSize = comp.size;
                const candidates = remainingForFree.filter((s) => s > compSize);
                if (!candidates.length) {
                    success = false;
                    break;
                }

                shuffleInPlace(candidates);
                let placed = false;
                for (const shipSize of candidates) {
                    let placements = this._enumeratePlacements(
                        shipSize,
                        new Set([...occupiedBySunk, ...occupiedByHit]),
                        new Set([...blockedBySunk, ...blockedByHit]),
                        comp,
                        new Set([...unsunkHits].filter((h) => !comp.has(h)))
                    );
                    placements = placements.filter((p) => {
                        for (const cell of p.cells()) {
                            if (this.constraints.misses.has(cell)) return false;
                        }
                        return true;
                    });

                    if (placements.length) {
                        const chosen = placements[Math.floor(Math.random() * placements.length)];
                        const placement = new ShipPlacement(hitShipId, shipSize, chosen.horizontal, chosen.anchor);
                        placedHitShips.set(hitShipId, placement);
                        hitShipId += 1;
                        const idx = remainingForFree.indexOf(shipSize);
                        if (idx >= 0) remainingForFree.splice(idx, 1);
                        const cells = placement.cells();
                        for (const cell of cells) occupiedByHit.add(cell);
                        for (const cell of cells) {
                            const [r, c] = parseKey(cell);
                            for (let dr = -1; dr <= 1; dr++) {
                                for (let dc = -1; dc <= 1; dc++) {
                                    if (dr === 0 && dc === 0) continue;
                                    const nr = r + dr;
                                    const nc = c + dc;
                                    if (nr >= 0 && nr < this.height && nc >= 0 && nc < this.width) {
                                        const key = coordKey(nr, nc);
                                        if (!occupiedByHit.has(key)) {
                                            blockedByHit.add(key);
                                        }
                                    }
                                }
                            }
                        }
                        placed = true;
                        break;
                    }
                }
                if (!placed) {
                    success = false;
                    break;
                }
            }

            if (!success) continue;

            if (remainingForFree.length) {
                const allForbidden = new Set([...forbiddenBase, ...occupiedByHit, ...blockedByHit]);
                const sampler = new ImportanceSampler(this.width, this.height, remainingForFree);
                for (let sisAttempt = 0; sisAttempt < 100; sisAttempt++) {
                    const board = sampler.sample();
                    if (!board) continue;
                    const occupiedFree = board.getOccupiedCells();
                    let invalid = false;
                    for (const cell of occupiedFree) {
                        if (allForbidden.has(cell)) {
                            invalid = true;
                            break;
                        }
                    }
                    if (invalid) continue;
                    const occupiedAll = new Set([...occupiedBySunk, ...occupiedByHit, ...occupiedFree]);
                    const state = this._boardFromOccupied(occupiedAll);
                    if (state && this.isStateValid(state)) {
                        return state;
                    }
                }
            } else {
                const occupiedAll = new Set([...occupiedBySunk, ...occupiedByHit]);
                const state = this._boardFromOccupied(occupiedAll);
                if (state && this.isStateValid(state)) {
                    return state;
                }
            }
        }

        return null;
    }
    
    // Timeout-aware version of _tryPlaceSunkShipsFirst
    _tryPlaceSunkShipsFirstWithTimeout(maxAttempts = 100, startTime = Date.now(), timeoutMs = 2000) {
        const sunkCellsToUse = this.constraints.sunk_cells.size > 0 ? this.constraints.sunk_cells : this.constraints.hits;
        const sunkComponents = this._getShipComponents(sunkCellsToUse);

        const sunkCounts = this.constraints.sunk_counts;
        const matchedComponents = [];

        const sizes = [...sunkCounts.keys()].sort((a, b) => b - a);
        for (const size of sizes) {
            const needed = sunkCounts.get(size);
            for (let i = 0; i < needed; i++) {
                let found = false;
                for (let j = 0; j < sunkComponents.length; j++) {
                    const comp = sunkComponents[j];
                    if (comp.size === size && this._isValidShipLine(comp)) {
                        matchedComponents.push([size, comp]);
                        sunkComponents.splice(j, 1);
                        found = true;
                        break;
                    }
                }
            }
        }

        if (matchedComponents.length !== this.constraints.sunk_sizes.length) {
            return null;
        }

        const placedShips = new Map();
        let shipId = 0;
        for (const [, comp] of matchedComponents) {
            const placement = ShipPlacement.fromCells(shipId, comp);
            if (!placement) return null;
            placedShips.set(shipId, placement);
            shipId += 1;
        }

        const occupiedBySunk = new Set();
        const blockedBySunk = new Set();
        for (const ship of placedShips.values()) {
            for (const cell of ship.cells()) {
                occupiedBySunk.add(cell);
            }
        }
        for (const cell of occupiedBySunk) {
            const [r, c] = parseKey(cell);
            for (let dr = -1; dr <= 1; dr++) {
                for (let dc = -1; dc <= 1; dc++) {
                    if (dr === 0 && dc === 0) continue;
                    const nr = r + dr;
                    const nc = c + dc;
                    if (nr >= 0 && nr < this.height && nc >= 0 && nc < this.width) {
                        const key = coordKey(nr, nc);
                        if (!occupiedBySunk.has(key)) {
                            blockedBySunk.add(key);
                        }
                    }
                }
            }
        }

        const unsunkHits = this.constraints.unsunk_hits;
        if (this.constraints.remaining_sizes.length === 0) {
            if (unsunkHits.size === 0) {
                const state = this._boardFromOccupied(occupiedBySunk);
                if (state && this.isStateValid(state)) return state;
            }
            return null;
        }

        let unsunkComponents = [];
        if (unsunkHits.size > 0) {
            unsunkComponents = this._getShipComponents(unsunkHits);
            const maxComponent = Math.max(...unsunkComponents.map((c) => c.size));
            if (!this.constraints.remaining_sizes.some((s) => s > maxComponent)) {
                return null;
            }
        }

        const forbiddenBase = new Set([...occupiedBySunk, ...blockedBySunk, ...this.constraints.misses]);
        const numSunkShips = placedShips.size;

        // LIMITED attempts with timeout check
        for (let attempt = 0; attempt < maxAttempts; attempt++) {
            // Check timeout every 10 attempts
            if (attempt % 10 === 0 && Date.now() - startTime > timeoutMs) {
                throw new Error("_tryPlaceSunkShipsFirst timeout");
            }
            
            const placedHitShips = new Map();
            const remainingForFree = [...this.constraints.remaining_sizes];
            const occupiedByHit = new Set();
            const blockedByHit = new Set();
            let success = true;
            let hitShipId = numSunkShips;

            const shuffledComponents = [...unsunkComponents];
            shuffleInPlace(shuffledComponents);

            for (const comp of shuffledComponents) {
                const compSize = comp.size;
                const candidates = remainingForFree.filter((s) => s > compSize);
                if (!candidates.length) {
                    success = false;
                    break;
                }

                shuffleInPlace(candidates);
                let placed = false;
                for (const shipSize of candidates) {
                    let placements = this._enumeratePlacements(
                        shipSize,
                        new Set([...occupiedBySunk, ...occupiedByHit]),
                        new Set([...blockedBySunk, ...blockedByHit]),
                        comp,
                        new Set([...unsunkHits].filter((h) => !comp.has(h)))
                    );
                    placements = placements.filter((p) => {
                        for (const cell of p.cells()) {
                            if (this.constraints.misses.has(cell)) return false;
                        }
                        return true;
                    });

                    if (placements.length) {
                        const chosen = placements[Math.floor(Math.random() * placements.length)];
                        const placement = new ShipPlacement(hitShipId, shipSize, chosen.horizontal, chosen.anchor);
                        placedHitShips.set(hitShipId, placement);
                        hitShipId += 1;
                        const idx = remainingForFree.indexOf(shipSize);
                        if (idx >= 0) remainingForFree.splice(idx, 1);
                        const cells = placement.cells();
                        for (const cell of cells) occupiedByHit.add(cell);
                        for (const cell of cells) {
                            const [r, c] = parseKey(cell);
                            for (let dr = -1; dr <= 1; dr++) {
                                for (let dc = -1; dc <= 1; dc++) {
                                    if (dr === 0 && dc === 0) continue;
                                    const nr = r + dr;
                                    const nc = c + dc;
                                    if (nr >= 0 && nr < this.height && nc >= 0 && nc < this.width) {
                                        const key = coordKey(nr, nc);
                                        if (!occupiedByHit.has(key)) {
                                            blockedByHit.add(key);
                                        }
                                    }
                                }
                            }
                        }
                        placed = true;
                        break;
                    }
                }
                if (!placed) {
                    success = false;
                    break;
                }
            }

            if (!success) continue;

            if (remainingForFree.length) {
                const allForbidden = new Set([...forbiddenBase, ...occupiedByHit, ...blockedByHit]);
                const sampler = new ImportanceSampler(this.width, this.height, remainingForFree);
                // Reduced SIS attempts too
                for (let sisAttempt = 0; sisAttempt < 20; sisAttempt++) {
                    const board = sampler.sample();
                    if (!board) continue;
                    const occupiedFree = board.getOccupiedCells();
                    let invalid = false;
                    for (const cell of occupiedFree) {
                        if (allForbidden.has(cell)) {
                            invalid = true;
                            break;
                        }
                    }
                    if (invalid) continue;
                    const occupiedAll = new Set([...occupiedBySunk, ...occupiedByHit, ...occupiedFree]);
                    const state = this._boardFromOccupied(occupiedAll);
                    if (state && this.isStateValid(state)) {
                        return state;
                    }
                }
            } else {
                const occupiedAll = new Set([...occupiedBySunk, ...occupiedByHit]);
                const state = this._boardFromOccupied(occupiedAll);
                if (state && this.isStateValid(state)) {
                    return state;
                }
            }
        }

        return null;
    }

    _isValidShipLine(cells) {
        if (!cells || cells.size === 0) return false;
        if (cells.size === 1) return true;
        const coords = Array.from(cells).map(parseKey);
        const rows = [...new Set(coords.map(([r]) => r))].sort((a, b) => a - b);
        const cols = [...new Set(coords.map(([, c]) => c))].sort((a, b) => a - b);

        if (rows.length === 1 && cols.length === cells.size) {
            const colsSorted = coords.map(([, c]) => c).sort((a, b) => a - b);
            const contiguous = colsSorted.every((c, i) => i === 0 || c - colsSorted[i - 1] === 1);
            if (contiguous) return true;
        }

        if (cols.length === 1 && rows.length === cells.size) {
            const rowsSorted = coords.map(([r]) => r).sort((a, b) => a - b);
            const contiguous = rowsSorted.every((r, i) => i === 0 || r - rowsSorted[i - 1] === 1);
            if (contiguous) return true;
        }
        return false;
    }

    isStateValid(board) {
        const constraints = this.constraints;

        for (const cell of board.occupied) {
            const [r, c] = parseKey(cell);
            if (r < 0 || r >= this.height || c < 0 || c >= this.width) return false;
        }

        for (const cell of board.occupied) {
            if (constraints.misses.has(cell)) return false;
        }

        for (const hit of constraints.hits) {
            if (!board.occupied.has(hit)) return false;
        }

        const expectedTotal = constraints.full_fleet.reduce((a, b) => a + b, 0);
        if (board.occupied.size !== expectedTotal) return false;

        const lengths = [];
        for (const ship of board.ships.values()) lengths.push(ship.length);
        lengths.sort((a, b) => a - b);
        const fleetSorted = [...constraints.full_fleet].sort((a, b) => a - b);
        if (lengths.length !== fleetSorted.length ||
            lengths.some((v, i) => v !== fleetSorted[i])) {
            return false;
        }

        // Check that cells diagonal to unsunk hits are not occupied by OTHER ships
        // Use pre-computed unsunk_hits from MCMCConstraints
        for (const hit of constraints.unsunk_hits) {
            const [r, c] = parseKey(hit);
            const hitShipId = board.cell_to_ship.get(hit);
            // Diagonal cells around unsunk hits cannot contain ships (except the hit ship itself)
            for (const [dr, dc] of [[-1, -1], [-1, 1], [1, -1], [1, 1]]) {
                const nr = r + dr;
                const nc = c + dc;
                if (nr >= 0 && nr < this.height && nc >= 0 && nc < this.width) {
                    const key = coordKey(nr, nc);
                    if (board.occupied.has(key) && board.cell_to_ship.get(key) !== hitShipId) {
                        return false;
                    }
                }
            }
        }

        // Check that cells adjacent to sunk ships are not occupied
        for (const sunkCell of constraints.sunk_cells) {
            const [r, c] = parseKey(sunkCell);
            for (let dr = -1; dr <= 1; dr++) {
                for (let dc = -1; dc <= 1; dc++) {
                    if (dr === 0 && dc === 0) continue;
                    const nr = r + dr;
                    const nc = c + dc;
                    if (nr >= 0 && nr < this.height && nc >= 0 && nc < this.width) {
                        const key = coordKey(nr, nc);
                        // Adjacent cells to sunk ships cannot contain other ships
                        if (board.occupied.has(key) && !constraints.sunk_cells.has(key)) {
                            return false;
                        }
                    }
                }
            }
        }

        for (const ship of board.ships.values()) {
            const shipCells = ship.cells();
            for (const cell of shipCells) {
                const [r, c] = parseKey(cell);
                for (let dr = -1; dr <= 1; dr++) {
                    for (let dc = -1; dc <= 1; dc++) {
                        if (dr === 0 && dc === 0) continue;
                        const nr = r + dr;
                        const nc = c + dc;
                        const key = coordKey(nr, nc);
                        if (board.occupied.has(key)) {
                            if (board.cell_to_ship.get(key) !== ship.ship_id) {
                                return false;
                            }
                        }
                    }
                }
            }
        }

        const sunkCounts = new Map();
        const sunkShipCells = new Set();
        const sunkCellsSet = constraints.sunk_cells.size ? constraints.sunk_cells : new Set();

        if (sunkCellsSet.size) {
            for (const ship of board.ships.values()) {
                const shipCells = ship.cells();
                let allSunk = true;
                for (const cell of shipCells) {
                    if (!sunkCellsSet.has(cell)) {
                        allSunk = false;
                        break;
                    }
                }
                if (allSunk) {
                    sunkCounts.set(ship.length, (sunkCounts.get(ship.length) || 0) + 1);
                    for (const cell of shipCells) sunkShipCells.add(cell);
                }
            }
            const required = constraints.sunk_counts;
            if (sunkCounts.size !== required.size) return false;
            for (const [size, count] of required.entries()) {
                if ((sunkCounts.get(size) || 0) !== count) return false;
            }
            if (sunkCellsSet.size !== sunkShipCells.size) return false;
            for (const cell of sunkCellsSet) {
                if (!sunkShipCells.has(cell)) return false;
            }
        } else {
            for (const ship of board.ships.values()) {
                const shipCells = ship.cells();
                let allHit = true;
                for (const cell of shipCells) {
                    if (!constraints.hits.has(cell)) {
                        allHit = false;
                        break;
                    }
                }
                if (allHit) {
                    sunkCounts.set(ship.length, (sunkCounts.get(ship.length) || 0) + 1);
                    for (const cell of shipCells) sunkShipCells.add(cell);
                }
            }
            for (const [size, requiredCount] of constraints.sunk_counts.entries()) {
                if ((sunkCounts.get(size) || 0) < requiredCount) return false;
            }
        }

        const unsunkHitsForComponents = constraints.unsunk_hits.size ? constraints.unsunk_hits : new Set([...constraints.hits].filter((h) => !sunkShipCells.has(h)));
        if (unsunkHitsForComponents.size) {
            const unsunkComponents = this._getShipComponents(unsunkHitsForComponents);
            for (const component of unsunkComponents) {
                const shipIds = new Set();
                for (const hitCell of component) {
                    const shipId = board.cell_to_ship.get(hitCell);
                    if (shipId === undefined) return false;
                    shipIds.add(shipId);
                }
                if (shipIds.size !== 1) return false;
                const shipId = shipIds.values().next().value;
                const ship = board.ships.get(shipId);
                if (!ship) return false;
                if (sunkCellsSet.size) {
                    let allSunk = true;
                    for (const cell of ship.cells()) {
                        if (!sunkCellsSet.has(cell)) {
                            allSunk = false;
                            break;
                        }
                    }
                    if (allSunk) return false;
                }
                if (ship.length <= component.size) return false;
                for (const cell of component) {
                    if (!ship.cells().has(cell)) return false;
                }
            }
        }

        const remainingCells = new Set([...board.occupied].filter((c) => !sunkShipCells.has(c)));
        const expectedRemaining = constraints.remaining_sizes.reduce((a, b) => a + b, 0);
        if (remainingCells.size !== expectedRemaining) return false;
        if (board.occupied.size !== sunkShipCells.size + remainingCells.size) return false;

        return true;
    }

    _getShipComponents(occupied) {
        const visited = new Set();
        const components = [];
        for (const cell of occupied) {
            if (visited.has(cell)) continue;
            const stack = [cell];
            const comp = new Set();
            while (stack.length) {
                const cur = stack.pop();
                if (visited.has(cur)) continue;
                visited.add(cur);
                comp.add(cur);
                const [r, c] = parseKey(cur);
                for (const [dr, dc] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
                    const key = coordKey(r + dr, c + dc);
                    if (occupied.has(key) && !visited.has(key)) {
                        stack.push(key);
                    }
                }
            }
            components.push(comp);
        }
        return components;
    }

    _boardFromOccupied(occupied) {
        const components = this._getShipComponents(occupied);
        const ships = new Map();
        let shipId = 0;
        for (const comp of components) {
            const placement = ShipPlacement.fromCells(shipId, comp);
            if (!placement) return null;
            ships.set(shipId, placement);
            shipId += 1;
        }
        return new BoardState(this.width, this.height, ships);
    }

    _enumeratePlacements(length, occupiedOther, blockedOther, fixedHits = null, forbiddenHits = null, orientation = null) {
        const placements = [];
        const orientations = orientation !== null ? [orientation] : [true, false];
        for (const horiz of orientations) {
            for (let r = 0; r < this.height; r++) {
                for (let c = 0; c < this.width; c++) {
                    const ship = new ShipPlacement(-1, length, horiz, [r, c]);
                    const cells = ship.cells();
                    let outOfBounds = false;
                    for (const cell of cells) {
                        const [cr, cc] = parseKey(cell);
                        if (cr < 0 || cr >= this.height || cc < 0 || cc >= this.width) {
                            outOfBounds = true;
                            break;
                        }
                    }
                    if (outOfBounds) continue;
                    let invalid = false;
                    for (const cell of cells) {
                        if (occupiedOther.has(cell) || blockedOther.has(cell) || this.constraints.misses.has(cell)) {
                            invalid = true;
                            break;
                        }
                    }
                    if (invalid) continue;
                    if (fixedHits) {
                        for (const cell of fixedHits) {
                            if (!cells.has(cell)) {
                                invalid = true;
                                break;
                            }
                        }
                        if (invalid) continue;
                    }
                    if (forbiddenHits) {
                        for (const cell of cells) {
                            if (forbiddenHits.has(cell)) {
                                invalid = true;
                                break;
                            }
                        }
                        if (invalid) continue;
                    }
                    placements.push(ship);
                }
            }
        }
        return placements;
    }

    _classifySunkShipIds(board) {
        const sunkIds = new Set();
        if (this.constraints.sunk_cells.size) {
            for (const ship of board.ships.values()) {
                let allSunk = true;
                for (const cell of ship.cells()) {
                    if (!this.constraints.sunk_cells.has(cell)) {
                        allSunk = false;
                        break;
                    }
                }
                if (allSunk) sunkIds.add(ship.ship_id);
            }
        }
        return sunkIds;
    }

    _moveRemoveReinsert() {
        const board = this.state;
        if (!board) return false;
        const freeShips = [];
        for (const ship of board.ships.values()) {
            const cells = ship.cells();
            let hasHit = false;
            for (const cell of cells) {
                if (this.constraints.hits.has(cell)) {
                    hasHit = true;
                    break;
                }
            }
            if (!hasHit) freeShips.push(ship);
        }
        if (!freeShips.length) return false;
        const ship = freeShips[Math.floor(Math.random() * freeShips.length)];
        const removed = board.removeShip(ship.ship_id);
        const placements = this._enumeratePlacements(removed.length, board.occupied, board.blocked);
        if (!placements.length) {
            board.placeShip(removed);
            return false;
        }
        const newShip = placements[Math.floor(Math.random() * placements.length)];
        const replaced = new ShipPlacement(removed.ship_id, removed.length, newShip.horizontal, newShip.anchor);
        board.placeShip(replaced);
        if (this.isStateValid(board)) return true;
        board.removeShip(replaced.ship_id);
        board.placeShip(removed);
        return false;
    }

    _moveSlide() {
        const board = this.state;
        if (!board) return false;
        const sunkIds = this._classifySunkShipIds(board);
        const slideable = [];
        for (const ship of board.ships.values()) {
            if (!sunkIds.has(ship.ship_id)) slideable.push(ship);
        }
        if (!slideable.length) return false;
        const ship = slideable[Math.floor(Math.random() * slideable.length)];
        const deltas = [[-1, 0], [1, 0], [0, -1], [0, 1]];
        const [dr, dc] = deltas[Math.floor(Math.random() * deltas.length)];
        const newAnchor = [ship.anchor[0] + dr, ship.anchor[1] + dc];
        const candidate = new ShipPlacement(ship.ship_id, ship.length, ship.horizontal, newAnchor);
        board.removeShip(ship.ship_id);
        const cells = candidate.cells();
        for (const cell of cells) {
            const [r, c] = parseKey(cell);
            if (r < 0 || r >= this.height || c < 0 || c >= this.width) {
                board.placeShip(ship);
                return false;
            }
        }
        let invalid = false;
        for (const cell of cells) {
            if (board.occupied.has(cell) || board.blocked.has(cell) || this.constraints.misses.has(cell)) {
                invalid = true;
                break;
            }
        }
        if (!invalid) {
            const oldHits = [...ship.cells()].filter((c) => this.constraints.hits.has(c));
            const newHits = [...cells].filter((c) => this.constraints.hits.has(c));
            if (oldHits.length && !oldHits.every((c) => newHits.includes(c))) {
                board.placeShip(ship);
                return false;
            }
            board.placeShip(candidate);
            if (this.isStateValid(board)) return true;
            board.removeShip(candidate.ship_id);
        }
        board.placeShip(ship);
        return false;
    }

    _moveRotate() {
        const board = this.state;
        if (!board) return false;
        const sunkIds = this._classifySunkShipIds(board);
        const rotatable = [];
        for (const ship of board.ships.values()) {
            if (ship.length >= 2 && !sunkIds.has(ship.ship_id)) rotatable.push(ship);
        }
        if (!rotatable.length) return false;
        const ship = rotatable[Math.floor(Math.random() * rotatable.length)];
        const candidate = new ShipPlacement(ship.ship_id, ship.length, !ship.horizontal, ship.anchor);
        board.removeShip(ship.ship_id);
        const cells = candidate.cells();
        for (const cell of cells) {
            const [r, c] = parseKey(cell);
            if (r < 0 || r >= this.height || c < 0 || c >= this.width) {
                board.placeShip(ship);
                return false;
            }
        }
        const oldHits = [...ship.cells()].filter((c) => this.constraints.hits.has(c));
        const newHits = [...cells].filter((c) => this.constraints.hits.has(c));
        if (oldHits.length && !oldHits.every((c) => newHits.includes(c))) {
            board.placeShip(ship);
            return false;
        }
        let invalid = false;
        for (const cell of cells) {
            if (board.occupied.has(cell) || board.blocked.has(cell) || this.constraints.misses.has(cell)) {
                invalid = true;
                break;
            }
        }
        if (!invalid) {
            board.placeShip(candidate);
            if (this.isStateValid(board)) return true;
            board.removeShip(candidate.ship_id);
        }
        board.placeShip(ship);
        return false;
    }

    _moveReshapeHits() {
        const board = this.state;
        if (!board) return false;
        const sunkIds = this._classifySunkShipIds(board);
        const hitShips = [];
        for (const ship of board.ships.values()) {
            if (!sunkIds.has(ship.ship_id)) {
                for (const cell of ship.cells()) {
                    if (this.constraints.hits.has(cell)) {
                        hitShips.push(ship);
                        break;
                    }
                }
            }
        }
        if (!hitShips.length) return false;
        const ship = hitShips[Math.floor(Math.random() * hitShips.length)];
        const fixedHits = new Set([...ship.cells()].filter((c) => this.constraints.hits.has(c)));
        const forbiddenHits = new Set([...this.constraints.hits].filter((c) => !fixedHits.has(c)));
        board.removeShip(ship.ship_id);
        const placements = this._enumeratePlacements(
            ship.length,
            board.occupied,
            board.blocked,
            fixedHits,
            forbiddenHits
        );
        if (!placements.length) {
            board.placeShip(ship);
            return false;
        }
        const newShip = placements[Math.floor(Math.random() * placements.length)];
        const placed = new ShipPlacement(ship.ship_id, ship.length, newShip.horizontal, newShip.anchor);
        board.placeShip(placed);
        if (this.isStateValid(board)) return true;
        board.removeShip(placed.ship_id);
        board.placeShip(ship);
        return false;
    }

    _moveSwapHitShips() {
        const board = this.state;
        if (!board) return false;
        const sunkIds = this._classifySunkShipIds(board);
        const hitShips = [];
        for (const ship of board.ships.values()) {
            if (!sunkIds.has(ship.ship_id)) {
                for (const cell of ship.cells()) {
                    if (this.constraints.hits.has(cell)) {
                        hitShips.push(ship);
                        break;
                    }
                }
            }
        }
        if (!hitShips.length) return false;
        const shipWithHits = hitShips[Math.floor(Math.random() * hitShips.length)];
        const fixedHits = new Set([...shipWithHits.cells()].filter((c) => this.constraints.hits.has(c)));

        const noHitShips = [];
        for (const ship of board.ships.values()) {
            if (sunkIds.has(ship.ship_id)) continue;
            if (ship.length === shipWithHits.length) continue;
            let hasHit = false;
            for (const cell of ship.cells()) {
                if (this.constraints.hits.has(cell)) {
                    hasHit = true;
                    break;
                }
            }
            if (!hasHit) noHitShips.push(ship);
        }
        if (!noHitShips.length) return false;

        const swapShip = noHitShips[Math.floor(Math.random() * noHitShips.length)];
        if (swapShip.length <= fixedHits.size) return false;

        board.removeShip(shipWithHits.ship_id);
        board.removeShip(swapShip.ship_id);

        const forbiddenHits = new Set([...this.constraints.hits].filter((c) => !fixedHits.has(c)));
        const swapPlacements = this._enumeratePlacements(
            swapShip.length,
            board.occupied,
            board.blocked,
            fixedHits,
            forbiddenHits
        );
        if (!swapPlacements.length) {
            board.placeShip(shipWithHits);
            board.placeShip(swapShip);
            return false;
        }
        const newSwap = swapPlacements[Math.floor(Math.random() * swapPlacements.length)];
        const placedSwap = new ShipPlacement(swapShip.ship_id, swapShip.length, newSwap.horizontal, newSwap.anchor);
        board.placeShip(placedSwap);

        const origPlacements = this._enumeratePlacements(
            shipWithHits.length,
            board.occupied,
            board.blocked,
            new Set(),
            this.constraints.hits
        );
        if (!origPlacements.length) {
            board.removeShip(placedSwap.ship_id);
            board.placeShip(shipWithHits);
            board.placeShip(swapShip);
            return false;
        }
        const newOrig = origPlacements[Math.floor(Math.random() * origPlacements.length)];
        const placedOrig = new ShipPlacement(shipWithHits.ship_id, shipWithHits.length, newOrig.horizontal, newOrig.anchor);
        board.placeShip(placedOrig);
        if (this.isStateValid(board)) return true;
        board.removeShip(placedSwap.ship_id);
        board.removeShip(placedOrig.ship_id);
        board.placeShip(shipWithHits);
        board.placeShip(swapShip);
        return false;
    }

    step() {
        if (!this.state) throw new Error("MCMC state not initialized");
        const total = this._move_weights.reduce((a, b) => a + b, 0);
        let r = Math.random() * total;
        let idx = 0;
        for (; idx < this._move_weights.length; idx++) {
            r -= this._move_weights[idx];
            if (r <= 0) break;
        }
        const move = this._move_keys[Math.min(idx, this._move_keys.length - 1)];
        if (move === "remove_reinsert") return this._moveRemoveReinsert();
        if (move === "slide") return this._moveSlide();
        if (move === "rotate") return this._moveRotate();
        if (move === "reshape_hits") return this._moveReshapeHits();
        if (move === "swap_hit_ships") return this._moveSwapHitShips();
        return false;
    }

    burnIn(nSteps) {
        for (let i = 0; i < nSteps; i++) {
            this.step();
        }
    }
}

// ============================================================
// MCMCBot Class
// ============================================================
class MCMCBot {
    constructor() {
        this.reset();
    }

    reset() {
        this.samples = [];
        this.sampleCount = 0;
        this._mcmc = null;
        this._mcmcFailed = false;
        this._initialSampler = null;
        this._constraints = null;
    }

    _buildConstraints(raw) {
        return new MCMCConstraints({
            hits: raw.hits || [],
            misses: raw.misses || [],
            sunkSizes: raw.sunkSizes || [],
            remainingSizes: raw.remainingSizes || CONFIG.shipSizes,
            sunkCells: raw.sunkCells || []
        });
    }

    _isInitialState(constraints) {
        return constraints.hits.size === 0 &&
            constraints.misses.size === 0 &&
            constraints.sunk_cells.size === 0;
    }

    _ensureSamplerInitialized(constraints) {
        if (this._isInitialState(constraints)) {
            if (!this._initialSampler) {
                this._initialSampler = new ImportanceSampler(
                    CONFIG.gridWidth,
                    CONFIG.gridHeight,
                    CONFIG.shipSizes
                );
            }
            return;
        }

        // Mid-game: need MCMC sampler
        const isNewMCMC = !this._mcmc;
        let needsInit = isNewMCMC || !this._mcmc.state || !this._mcmc.isStateValid(this._mcmc.state);
        
        if (isNewMCMC) {
            this._mcmc = new MidgameMCMCSampler(CONFIG.gridWidth, CONFIG.gridHeight, constraints);
            
            // Filter existing samples (like Python does)
            if (this.samples.length > 0) {
                this.samples = this.samples.filter((s) => this._mcmc.isStateValid(s));
                this.sampleCount = this.samples.length;
                console.log(`Filtered samples: ${this.sampleCount} still valid`);
            }
        } else {
            this._mcmc.constraints = constraints;
        }
        
        // KEY OPTIMIZATION: Use existing valid sample as MCMC state (avoids slow SIS init)
        if (needsInit && this.samples.length > 0) {
            const randomSample = this.samples[Math.floor(Math.random() * this.samples.length)];
            if (randomSample && this._mcmc.isStateValid(randomSample)) {
                this._mcmc.state = randomSample.copy();
                needsInit = false;
                console.log("MCMC state recovered from existing sample - skipping SIS");
                // Quick burn-in (50 steps is fast - just milliseconds)
                this._mcmc.burnIn(50);
            }
        }
        
        if (needsInit) {
            this._mcmcFailed = false;
            const maxInitTime = CONFIG.maxInitTime || 5000;
            const maxAttempts = CONFIG.maxInitAttempts || 20000;
            
            try {
                // Simple SIS initialization like Python
                this._mcmc.initializeWithSISWithTimeout(maxAttempts, maxInitTime);
                // Quick burn-in (500 steps is fast - ~50ms)
                this._mcmc.burnIn(500);
                console.log("MCMC burn-in complete");
            } catch (err) {
                console.warn("MCMC init failed:", err.message);
                // One retry with more attempts
                try {
                    this._mcmc.initializeWithSISWithTimeout(50000, 5000);
                    this._mcmc.burnIn(500);
                } catch (err2) {
                    console.warn("MCMC retry failed, using fallback:", err2.message);
                    this._mcmcFailed = true;
                }
            }
        }
    }

    _boardStateFromOccupied(occupied) {
        const components = getShipComponents(occupied);
        const ships = new Map();
        let shipId = 0;
        for (const comp of components) {
            const placement = ShipPlacement.fromCells(shipId, comp);
            if (!placement) return null;
            ships.set(shipId, placement);
            shipId += 1;
        }
        return new BoardState(CONFIG.gridWidth, CONFIG.gridHeight, ships);
    }

    _generateSampleBatch(batchSize, constraints) {
        if (this._mcmcFailed) return;
        
        const MAX_SAMPLES = 10000;
        if (this.samples.length >= MAX_SAMPLES) {
            this.samples = this.samples.slice(-MAX_SAMPLES / 2);
            this.sampleCount = this.samples.length;
        }
        
        if (this._isInitialState(constraints)) {
            let generated = 0;
            let attempts = 0;
            const maxAttempts = batchSize * 10; // Safety limit to prevent infinite loop
            while (generated < batchSize && attempts < maxAttempts) {
                attempts++;
                const board = this._initialSampler.sample();
                if (board) {
                    const state = this._boardStateFromOccupied(board.getOccupiedCells());
                    if (state) {
                        this.samples.push(state);
                        this.sampleCount += 1;
                        generated += 1;
                    }
                }
            }
            return;
        }

        if (!this._mcmc || !this._mcmc.state) return;
        for (let i = 0; i < batchSize; i++) {
            for (let j = 0; j < CONFIG.mcmcSpacing; j++) {
                this._mcmc.step();
            }
            this.samples.push(this._mcmc.state.copy());
            this.sampleCount += 1;
        }
    }

    ensureMinSamples(rawConstraints) {
        const constraints = this._buildConstraints(rawConstraints);
        this._constraints = constraints;
        
        // Update existing MCMC if exists
        if (this._mcmc) {
            this._mcmc.constraints = constraints;
            this.samples = this.samples.filter((s) => this._mcmc.isStateValid(s));
            this.sampleCount = this.samples.length;
        }
        
        this._ensureSamplerInitialized(constraints);
        
        // CRITICAL: If MCMC failed, skip sampling and use fallback
        if (this._mcmcFailed) {
            console.warn("MCMC failed during initialization, will use fallback");
            return this.sampleCount;
        }
        
        const startTime = Date.now();
        const batchSize = 50;
        let previousSampleCount = this.sampleCount;

        while (this.sampleCount < CONFIG.minSamples &&
               Date.now() - startTime < CONFIG.maxSamplingTime) {
            this._generateSampleBatch(batchSize, constraints);
            
            // CRITICAL: If no samples were generated, MCMC is broken - exit immediately
            // (but skip this check for initial state since ImportanceSampler should always work)
            if (this.sampleCount === previousSampleCount && !this._isInitialState(constraints)) {
                console.warn("No samples generated in batch, MCMC may have failed");
                this._mcmcFailed = true;
                break;
            }
            previousSampleCount = this.sampleCount;
        }

        return this.sampleCount;
    }

    chooseShot(playerShots, rawConstraints = null) {
        const shotSet = new Set(playerShots.map((s) => coordKey(s.row, s.col)));

        if (!this._mcmcFailed && this.samples.length) {
            const counts = new Map();
            for (const state of this.samples) {
                for (const cell of state.occupied) {
                    if (!shotSet.has(cell)) {
                        counts.set(cell, (counts.get(cell) || 0) + 1);
                    }
                }
            }
            if (counts.size) {
                let max = 0;
                let best = [];
                for (const [cell, freq] of counts.entries()) {
                    if (freq > max) {
                        max = freq;
                        best = [cell];
                    } else if (freq === max) {
                        best.push(cell);
                    }
                }
                const chosen = best[Math.floor(Math.random() * best.length)];
                const [row, col] = parseKey(chosen);
                return { row, col, usedFallback: false };
            }
        }

        // FALLBACK
        if (rawConstraints) {
            const constraints = this._buildConstraints(rawConstraints);
            
            // Build forbidden cells set (cells that cannot contain ships)
            const forbidden = new Set(constraints.misses);
            
            // Diagonal cells around unsunk hits (ships can't touch diagonally)
            for (const hit of constraints.unsunk_hits) {
                const [r, c] = parseKey(hit);
                for (const [dr, dc] of [[-1, -1], [-1, 1], [1, -1], [1, 1]]) {
                    const nr = r + dr;
                    const nc = c + dc;
                    if (nr >= 0 && nr < CONFIG.gridHeight && nc >= 0 && nc < CONFIG.gridWidth) {
                        forbidden.add(coordKey(nr, nc));
                    }
                }
            }
            
            // All cells adjacent to sunk ships
            for (const sunkCell of constraints.sunk_cells) {
                const [r, c] = parseKey(sunkCell);
                for (let dr = -1; dr <= 1; dr++) {
                    for (let dc = -1; dc <= 1; dc++) {
                        if (dr === 0 && dc === 0) continue;
                        const nr = r + dr;
                        const nc = c + dc;
                        if (nr >= 0 && nr < CONFIG.gridHeight && nc >= 0 && nc < CONFIG.gridWidth) {
                            forbidden.add(coordKey(nr, nc));
                        }
                    }
                }
            }
            
            // First priority: cells adjacent to unsunk hits (hunt mode)
            if (constraints.unsunk_hits.size) {
                const candidates = [];
                for (const hit of constraints.unsunk_hits) {
                    const [r, c] = parseKey(hit);
                    for (const [dr, dc] of [[0, 1], [0, -1], [1, 0], [-1, 0]]) {
                        const nr = r + dr;
                        const nc = c + dc;
                        if (nr >= 0 && nr < CONFIG.gridHeight && nc >= 0 && nc < CONFIG.gridWidth) {
                            const key = coordKey(nr, nc);
                            // Must not be already shot and not forbidden
                            if (!shotSet.has(key) && !forbidden.has(key) && !candidates.includes(key)) {
                                candidates.push(key);
                            }
                        }
                    }
                }
                if (candidates.length) {
                    const chosen = candidates[Math.floor(Math.random() * candidates.length)];
                    const [row, col] = parseKey(chosen);
                    return { row, col, usedFallback: true };
                }
            }
            
            // Second priority: any cell not shot and not forbidden
            const available = [];
            for (let r = 0; r < CONFIG.gridHeight; r++) {
                for (let c = 0; c < CONFIG.gridWidth; c++) {
                    const key = coordKey(r, c);
                    if (!shotSet.has(key) && !forbidden.has(key)) {
                        available.push({ row: r, col: c });
                    }
                }
            }
            if (available.length) {
                const chosen = available[Math.floor(Math.random() * available.length)];
                return { ...chosen, usedFallback: true };
            }
        }

        // Last resort: any unshot cell
        const available = [];
        for (let r = 0; r < CONFIG.gridHeight; r++) {
            for (let c = 0; c < CONFIG.gridWidth; c++) {
                const key = coordKey(r, c);
                if (!shotSet.has(key)) {
                    available.push({ row: r, col: c });
                }
            }
        }
        if (available.length) {
            const chosen = available[Math.floor(Math.random() * available.length)];
            return { ...chosen, usedFallback: true };
        }

        return null;
    }
}

// ============================================================
// Cloud Function: getBotMove
// ============================================================
exports.getBotMove = functions
    .runWith({
        timeoutSeconds: 30,
        memory: "256MB"
    })
    .https.onCall(async (data, context) => {
        // Verify authentication
        if (!context.auth) {
            throw new functions.https.HttpsError(
                "unauthenticated",
                "User must be authenticated to use the bot."
            );
        }

        const { constraints, playerShots } = data;

        if (!constraints || !playerShots) {
            throw new functions.https.HttpsError(
                "invalid-argument",
                "Missing constraints or playerShots in request."
            );
        }

        try {
            const bot = new MCMCBot();
            
            // Run sampling
            const sampleCount = bot.ensureMinSamples(constraints);
            
            // Choose shot
            const shot = bot.chooseShot(playerShots, constraints);
            
            if (!shot) {
                throw new functions.https.HttpsError(
                    "internal",
                    "Bot failed to choose a valid shot."
                );
            }

            return {
                row: shot.row,
                col: shot.col,
                usedFallback: shot.usedFallback,
                sampleCount: sampleCount
            };
        } catch (error) {
            console.error("Bot error:", error);
            throw new functions.https.HttpsError(
                "internal",
                `Bot computation failed: ${error.message}`
            );
        }
    });

// ============================================================
// Helper: Generate random ship placement for bot
// ============================================================
function generateBotShips() {
    const sampler = new ImportanceSampler(CONFIG.gridWidth, CONFIG.gridHeight, CONFIG.shipSizes);
    
    for (let attempt = 0; attempt < 1000; attempt++) {
        const board = sampler.sample();
        if (board) {
            // Convert to array of ship objects
            const ships = [];
            const components = getShipComponents(board.getOccupiedCells());
            
            components.forEach((comp, index) => {
                const cells = Array.from(comp);
                ships.push({
                    id: index,
                    cells: cells,
                    hits: [],
                    sunk: false
                });
            });
            
            return ships;
        }
    }
    
    throw new Error("Failed to generate valid ship placement");
}

// ============================================================
// Cloud Function: getActiveGame
// Returns the current active game state if one exists
// ============================================================
exports.getActiveGame = functions
    .runWith({
        timeoutSeconds: 10,
        memory: "256MB"
    })
    .https.onCall(async (data, context) => {
        if (!context.auth) {
            throw new functions.https.HttpsError(
                "unauthenticated",
                "User must be authenticated."
            );
        }

        const userId = context.auth.uid;
        const db = admin.firestore();

        try {
            const gameDoc = await db.collection("secure_game_data").doc(userId).get();
            
            if (!gameDoc.exists) {
                return { hasActiveGame: false };
            }

            const gameData = gameDoc.data();
            
            // If game is over, no active game
            if (gameData.isGameOver) {
                return { hasActiveGame: false };
            }

            // Build lookup maps for hit detection
            const botShipsMap = gameData.visibleBotShipsMap || {};
            const playerShipsMap = gameData.playerShipsMap || {};

            // Convert player shots (against bot ships) to include hit info
            const playerShotsWithHits = (gameData.playerShots || []).map(shotKey => {
                const [row, col] = shotKey.split(',').map(Number);
                const hit = botShipsMap[shotKey] !== undefined;
                return { row, col, hit };
            });

            // Convert bot shots (against player ships) to include hit info
            const botShotsWithHits = (gameData.botShots || []).map(shotKey => {
                const [row, col] = shotKey.split(',').map(Number);
                const hit = playerShipsMap[shotKey] !== undefined;
                return { row, col, hit };
            });

            // Return game state for resumption (without revealing bot ship positions)
            return {
                hasActiveGame: true,
                gameId: gameData.gameId,
                currentTurn: gameData.currentTurn,
                starter: gameData.starter,
                moveVersion: gameData.moveVersion || 0,
                // Player's own ships (they already know these)
                playerShips: gameData.playerShips,
                // Shots made by player (against bot's ships) - with hit info
                playerShots: playerShotsWithHits,
                // Shots made by bot (against player's ships) - with hit info
                botShots: botShotsWithHits,
                // Bot ship sizes only (not positions)
                botShipSizes: gameData.visibleBotShips.map(s => s.cells.length).sort((a, b) => b - a),
                // Which bot ships have been sunk (cells revealed)
                sunkBotShips: gameData.visibleBotShips.filter(s => s.sunk).map(s => ({
                    size: s.cells.length,
                    cells: s.cells
                })),
                botFallbackCount: gameData.botFallbackCount || 0
            };
        } catch (error) {
            console.error("Failed to get active game:", error);
            throw new functions.https.HttpsError(
                "internal",
                `Failed to get active game: ${error.message}`
            );
        }
    });

// ============================================================
// Cloud Function: abandonGame
// Abandons the current active game so user can start a new one
// ============================================================
exports.abandonGame = functions
    .runWith({
        timeoutSeconds: 10,
        memory: "256MB"
    })
    .https.onCall(async (data, context) => {
        if (!context.auth) {
            throw new functions.https.HttpsError(
                "unauthenticated",
                "User must be authenticated."
            );
        }

        // Only admin can abandon games (users must complete their games)
        const userEmail = context.auth.token.email;
        if (userEmail !== ADMIN_EMAIL) {
            throw new functions.https.HttpsError(
                "permission-denied",
                "Only admin can abandon games."
            );
        }

        // Get target userId from data (admin can abandon any user's game)
        const userId = data.targetUserId || context.auth.uid;
        const db = admin.firestore();

        try {
            const gameDoc = await db.collection("secure_game_data").doc(userId).get();
            
            if (!gameDoc.exists) {
                return { success: true, message: "No active game to abandon" };
            }

            const gameData = gameDoc.data();
            
            if (gameData.isGameOver) {
                // Game already over, just delete the document
                await db.collection("secure_game_data").doc(userId).delete();
                clearCachedBot(gameData.gameId);
                return { success: true, message: "Cleaned up completed game" };
            }

            // Mark the game as abandoned and delete
            // Could optionally record this as a loss, but for now just delete
            await db.collection("secure_game_data").doc(userId).delete();
            // Clear the bot cache for this game
            clearCachedBot(gameData.gameId);
            
            return { success: true, message: "Game abandoned successfully" };
        } catch (error) {
            console.error("Failed to abandon game:", error);
            throw new functions.https.HttpsError(
                "internal",
                `Failed to abandon game: ${error.message}`
            );
        }
    });

// ============================================================
// Cloud Function: initializeSecureGame
// Creates a new game with BOTH bot and player ships stored securely on server
// Will fail if user already has an active game (must abandon first)
// ============================================================
exports.initializeSecureGame = functions
    .runWith({
        timeoutSeconds: 10,
        memory: "256MB"
    })
    .https.onCall(async (data, context) => {
        if (!context.auth) {
            throw new functions.https.HttpsError(
                "unauthenticated",
                "User must be authenticated to start a game."
            );
        }

        const userId = context.auth.uid;
        const userEmail = context.auth.token.email || "unknown";
        const { playerShips, forceNew } = data;
        // Note: startedBy is intentionally NOT accepted from client to prevent cheating

        if (!playerShips || !Array.isArray(playerShips)) {
            throw new functions.https.HttpsError(
                "invalid-argument",
                "Player ships are required."
            );
        }

        // Comprehensive player ship validation (anti-cheat)
        const validationError = validatePlayerShips(playerShips);
        if (validationError) {
            throw new functions.https.HttpsError(
                "invalid-argument",
                validationError
            );
        }

        try {
            const db = admin.firestore();
            const gameRef = db.collection("secure_game_data").doc(userId);
            
            // Generate bot ships and game data BEFORE transaction (for efficiency)
            const botShips = generateBotShips();
            const gameId = `game_${Date.now()}_${Math.random().toString(36).substring(2, 11)}`;
            // Always generate starter server-side to prevent cheating
            const starter = Math.random() < 0.5 ? "player" : "bot";
            
            // Build player ships map for hit detection
            const playerShipsMap = {};
            const playerShipsCopy = JSON.parse(JSON.stringify(playerShips)); // Deep copy
            playerShipsCopy.forEach(ship => {
                ship.cells.forEach(cell => {
                    playerShipsMap[cell] = ship.id;
                });
                ship.hits = [];
                ship.sunk = false;
            });
            
            // Use transaction for atomic check-and-create
            const result = await db.runTransaction(async (transaction) => {
                const existingGameDoc = await transaction.get(gameRef);
                
                if (existingGameDoc.exists) {
                    const existingGame = existingGameDoc.data();
                    if (!existingGame.isGameOver && !forceNew) {
                        // Another tab already created an active game
                        throw new functions.https.HttpsError(
                            "already-exists",
                            "You already have an active game. Please continue or abandon it first."
                        );
                    }
                }
                
                // Create new game atomically
                const gameData = {
                    gameId: gameId,
                    visibleBotShips: botShips,
                    visibleBotShipsMap: botShips.reduce((acc, ship) => {
                        ship.cells.forEach(cell => acc[cell] = ship.id);
                        return acc;
                    }, {}),
                    playerShips: playerShipsCopy,
                    playerShipsMap: playerShipsMap,
                    playerShots: [],
                    botShots: [],
                    currentTurn: starter,
                    starter: starter,
                    isGameOver: false,
                    winner: null,
                    userId: userId,
                    userEmail: userEmail,
                    botFallbackCount: 0,
                    moveVersion: 0,
                    createdAt: admin.firestore.FieldValue.serverTimestamp(),
                    updatedAt: admin.firestore.FieldValue.serverTimestamp()
                };
                
                transaction.set(gameRef, gameData);
                
                return {
                    gameId: gameId,
                    currentTurn: starter,
                    botShipSizes: botShips.map(s => s.cells.length).sort((a, b) => b - a)
                };
            });

            // Return game info without any ship positions
            return {
                success: true,
                isNewGame: true,
                gameId: result.gameId,
                currentTurn: result.currentTurn,
                moveVersion: 0,
                botShipSizes: result.botShipSizes
            };
        } catch (error) {
            if (error instanceof functions.https.HttpsError) {
                throw error;
            }
            console.error("Failed to initialize game:", error);
            throw new functions.https.HttpsError(
                "internal",
                `Failed to initialize game: ${error.message}`
            );
        }
    });

// ============================================================
// Cloud Function: processPlayerShot
// Validates player shot against hidden bot ships
// Uses Firestore transaction for atomic read-modify-write
// ============================================================
exports.processPlayerShot = functions
    .runWith({
        timeoutSeconds: 10,
        memory: "256MB"
    })
    .https.onCall(async (data, context) => {
        if (!context.auth) {
            throw new functions.https.HttpsError(
                "unauthenticated",
                "User must be authenticated."
            );
        }

        const userId = context.auth.uid;
        const { row, col, expectedVersion } = data;

        if (typeof row !== "number" || typeof col !== "number") {
            throw new functions.https.HttpsError(
                "invalid-argument",
                "Row and column are required."
            );
        }
        
        // Validate shot is within bounds (anti-cheat)
        if (row < 0 || row >= CONFIG.gridHeight || col < 0 || col >= CONFIG.gridWidth) {
            throw new functions.https.HttpsError(
                "invalid-argument",
                "Shot coordinates out of bounds."
            );
        }

        const shotKey = coordKey(row, col);
        const db = admin.firestore();
        const gameRef = db.collection("secure_game_data").doc(userId);

        try {
            // Use transaction for atomic read-modify-write
            // This prevents race conditions between multiple tabs/windows
            const result = await db.runTransaction(async (transaction) => {
                const gameDoc = await transaction.get(gameRef);
                
                if (!gameDoc.exists) {
                    throw new functions.https.HttpsError(
                        "not-found",
                        "No active game found."
                    );
                }

                const gameData = gameDoc.data();
                
                if (gameData.isGameOver) {
                    throw new functions.https.HttpsError(
                        "failed-precondition",
                        "Game is already over."
                    );
                }

                if (gameData.currentTurn !== "player") {
                    throw new functions.https.HttpsError(
                        "failed-precondition",
                        "Not player's turn."
                    );
                }

                // Check for stale version (client is out of sync)
                const currentVersion = gameData.moveVersion || 0;
                if (typeof expectedVersion === "number" && expectedVersion !== currentVersion) {
                    throw new functions.https.HttpsError(
                        "aborted",
                        "Game state has changed. Please refresh to sync.",
                        { currentVersion, expectedVersion }
                    );
                }

                // Check if already shot there
                if (gameData.playerShots.includes(shotKey)) {
                    throw new functions.https.HttpsError(
                        "failed-precondition",
                        "Already shot at this location."
                    );
                }

                // Check if hit
                const botShipsMap = gameData.visibleBotShipsMap;
                const botShips = gameData.visibleBotShips;
                const isHit = botShipsMap.hasOwnProperty(shotKey);
                
                let sunkShip = null;
                let sunkShipCells = null;
                let isGameOver = false;
                let winner = null;

                // Update player shots
                const newPlayerShots = [...gameData.playerShots, shotKey];

                if (isHit) {
                    // Find which ship was hit and update it
                    const shipId = botShipsMap[shotKey];
                    const ship = botShips.find(s => s.id === shipId);
                    
                    if (ship && !ship.hits.includes(shotKey)) {
                        ship.hits.push(shotKey);
                        
                        // Check if ship is sunk
                        if (ship.hits.length === ship.cells.length) {
                            ship.sunk = true;
                            sunkShip = {
                                size: ship.cells.length,
                                cells: ship.cells
                            };
                            sunkShipCells = ship.cells;
                        }
                    }

                    // Check if all ships sunk (player wins)
                    if (botShips.every(s => s.sunk)) {
                        isGameOver = true;
                        winner = "player";
                    }
                }

                // Determine next turn
                const nextTurn = isHit && !isGameOver ? "player" : "bot";

                // Update game state with incremented version (atomic with read)
                const newVersion = currentVersion + 1;
                transaction.update(gameRef, {
                    visibleBotShips: botShips,
                    playerShots: newPlayerShots,
                    currentTurn: nextTurn,
                    isGameOver: isGameOver,
                    winner: winner,
                    moveVersion: newVersion,
                    updatedAt: admin.firestore.FieldValue.serverTimestamp()
                });

                // Return result from transaction
                return {
                    hit: isHit,
                    row: row,
                    col: col,
                    sunk: sunkShip !== null,
                    sunkShip: sunkShip,
                    sunkShipCells: sunkShipCells,
                    isGameOver: isGameOver,
                    winner: winner,
                    currentTurn: nextTurn,
                    moveVersion: newVersion,
                    gameData: gameData,  // Pass for game record creation
                    newPlayerShots: newPlayerShots
                };
            });

            // If game is over (player wins), create game record and update stats
            // This happens AFTER the transaction commits
            if (result.isGameOver) {
                await createGameRecord(
                    db, 
                    result.gameData, 
                    result.gameData.botShots.length, 
                    result.newPlayerShots.length, 
                    result.winner, 
                    result.gameData.botFallbackCount || 0
                );
                // Clear the bot cache for this game
                clearCachedBot(result.gameData.gameId);
            }

            // Return clean result without internal data
            return {
                hit: result.hit,
                row: result.row,
                col: result.col,
                sunk: result.sunk,
                sunkShip: result.sunkShip,
                sunkShipCells: result.sunkShipCells,
                isGameOver: result.isGameOver,
                winner: result.winner,
                currentTurn: result.currentTurn,
                moveVersion: result.moveVersion
            };
        } catch (error) {
            if (error instanceof functions.https.HttpsError) {
                throw error;
            }
            console.error("Shot processing error:", error);
            throw new functions.https.HttpsError(
                "internal",
                `Failed to process shot: ${error.message}`
            );
        }
    });

// ============================================================
// Cloud Function: processBotShot
// Bot makes a shot against player's ships (stored on SERVER, not client)
// Uses Firestore transaction for atomic read-modify-write
// ============================================================
exports.processBotShot = functions
    .runWith({
        timeoutSeconds: 30,
        memory: "256MB"
    })
    .https.onCall(async (data, context) => {
        if (!context.auth) {
            throw new functions.https.HttpsError(
                "unauthenticated",
                "User must be authenticated."
            );
        }

        const userId = context.auth.uid;
        const { expectedVersion } = data;

        const db = admin.firestore();
        const gameRef = db.collection("secure_game_data").doc(userId);

        try {
            // First, do a quick read to get data for MCMC (CPU-intensive, outside transaction)
            const preCheckDoc = await gameRef.get();
            if (!preCheckDoc.exists) {
                throw new functions.https.HttpsError("not-found", "No active game found.");
            }
            const preCheckData = preCheckDoc.data();
            
            // Pre-check version to fail fast before expensive MCMC
            const preCheckVersion = preCheckData.moveVersion || 0;
            if (typeof expectedVersion === "number" && expectedVersion !== preCheckVersion) {
                throw new functions.https.HttpsError(
                    "aborted",
                    "Game state has changed. Please refresh to sync.",
                    { currentVersion: preCheckVersion, expectedVersion }
                );
            }

            // BUILD CONSTRAINTS FROM SERVER-SIDE AUTHORITATIVE DATA
            // This is critical - we cannot trust client-sent constraints
            const playerShips = preCheckData.playerShips || [];
            const playerShipsMap = preCheckData.playerShipsMap || {};
            const botShotsList = preCheckData.botShots || [];
            
            // Build hits, misses, sunk info from server data
            const hits = [];
            const misses = [];
            const sunkCells = [];
            const sunkSizes = [];
            const remainingSizes = [...CONFIG.shipSizes];
            
            for (const shotKey of botShotsList) {
                if (playerShipsMap.hasOwnProperty(shotKey)) {
                    hits.push(shotKey);
                } else {
                    misses.push(shotKey);
                }
            }
            
            // Process sunk ships
            for (const ship of playerShips) {
                if (ship.sunk) {
                    // Add all cells of sunk ship
                    for (const cell of ship.cells) {
                        sunkCells.push(cell);
                    }
                    sunkSizes.push(ship.cells.length);
                    // Remove from remaining sizes
                    const idx = remainingSizes.indexOf(ship.cells.length);
                    if (idx !== -1) {
                        remainingSizes.splice(idx, 1);
                    }
                }
            }
            
            // Server-built constraints
            const serverConstraints = {
                hits: hits,
                misses: misses,
                sunkCells: sunkCells,
                sunkSizes: sunkSizes,
                remainingSizes: remainingSizes
            };

            // Use MCMC to choose shot (CPU-intensive, done before transaction)
            // Use cached bot if available (warm instance optimization - like Python's sample reuse)
            let bot = getCachedBot(userId);
            const isWarmBot = bot !== null;
            if (!bot) {
                bot = new MCMCBot();
            }
            const sampleCount = bot.ensureMinSamples(serverConstraints);
            // Cache the bot for future moves on this warm instance
            setCachedBot(userId, bot);
            console.log(`Bot move: userId=${userId}, warmCache=${isWarmBot}, samples=${sampleCount}`);
            const botShots = botShotsList.map(key => {
                const [r, c] = parseKey(key);
                return { row: r, col: c };
            });
            const target = bot.chooseShot(botShots, serverConstraints);

            if (!target) {
                throw new functions.https.HttpsError("internal", "Bot failed to choose a shot.");
            }

            // Now use transaction for atomic update
            const result = await db.runTransaction(async (transaction) => {
                const gameDoc = await transaction.get(gameRef);
                
                if (!gameDoc.exists) {
                    throw new Error("GAME_NOT_FOUND");
                }

                const gameData = gameDoc.data();
                
                if (gameData.isGameOver) {
                    throw new Error("GAME_OVER");
                }

                if (gameData.currentTurn !== "bot") {
                    throw new Error("NOT_BOT_TURN");
                }

                // Check version again inside transaction (critical for atomicity)
                const currentVersion = gameData.moveVersion || 0;
                if (typeof expectedVersion === "number" && expectedVersion !== currentVersion) {
                    throw new Error(`VERSION_MISMATCH:${currentVersion}:${expectedVersion}`);
                }

                let shotKey = coordKey(target.row, target.col);
                let finalRow = target.row;
                let finalCol = target.col;

                // Ensure botShots array exists
                const botShots = gameData.botShots || [];

                // Check if already shot there - find random available cell
                if (botShots.includes(shotKey)) {
                    const available = [];
                    for (let r = 0; r < CONFIG.gridHeight; r++) {
                        for (let c = 0; c < CONFIG.gridWidth; c++) {
                            const key = coordKey(r, c);
                            if (!botShots.includes(key)) {
                                available.push({ r, c, key });
                            }
                        }
                    }
                    if (available.length > 0) {
                        const chosen = available[Math.floor(Math.random() * available.length)];
                        finalRow = chosen.r;
                        finalCol = chosen.c;
                        shotKey = chosen.key;
                    }
                }

                const newBotShots = [...botShots, shotKey];

                // Use SERVER-STORED player ships
                const playerShips = gameData.playerShips;
                const playerShipsMap = gameData.playerShipsMap;
                
                let isHit = playerShipsMap.hasOwnProperty(shotKey);
                let sunkShip = null;
                let isGameOver = false;
                let winner = null;

                if (isHit) {
                    const shipId = playerShipsMap[shotKey];
                    const ship = playerShips.find(s => s.id === shipId);
                    
                    if (ship) {
                        if (!ship.hits) ship.hits = [];
                        if (!ship.hits.includes(shotKey)) {
                            ship.hits.push(shotKey);
                        }
                        
                        if (ship.hits.length === ship.cells.length) {
                            ship.sunk = true;
                            sunkShip = { size: ship.cells.length, cells: ship.cells };
                        }
                    }

                    if (playerShips.every(s => s.sunk)) {
                        isGameOver = true;
                        winner = "bot";
                    }
                }

                const nextTurn = isHit && !isGameOver ? "bot" : "player";
                
                let botFallbackCount = gameData.botFallbackCount || 0;
                if (target.usedFallback) {
                    botFallbackCount++;
                }

                const newVersion = currentVersion + 1;
                transaction.update(gameRef, {
                    playerShips: playerShips,
                    botShots: newBotShots,
                    currentTurn: nextTurn,
                    isGameOver: isGameOver,
                    winner: winner,
                    botFallbackCount: botFallbackCount,
                    moveVersion: newVersion,
                    updatedAt: admin.firestore.FieldValue.serverTimestamp()
                });

                return {
                    row: finalRow,
                    col: finalCol,
                    hit: isHit,
                    sunk: sunkShip !== null,
                    sunkShip: sunkShip,
                    isGameOver: isGameOver,
                    winner: winner,
                    currentTurn: nextTurn,
                    usedFallback: target.usedFallback,
                    sampleCount: sampleCount,
                    moveVersion: newVersion,
                    gameData: gameData,
                    newBotShots: newBotShots,
                    botFallbackCount: botFallbackCount
                };
            });

            // Create game record after transaction commits
            if (result.isGameOver) {
                await createGameRecord(db, result.gameData, result.newBotShots.length, result.gameData.playerShots.length, result.winner, result.botFallbackCount);
                // Clear the bot cache for this game
                clearCachedBot(userId);
            }

            return {
                row: result.row,
                col: result.col,
                hit: result.hit,
                sunk: result.sunk,
                sunkShip: result.sunkShip,
                isGameOver: result.isGameOver,
                winner: result.winner,
                currentTurn: result.currentTurn,
                usedFallback: result.usedFallback,
                sampleCount: result.sampleCount,
                moveVersion: result.moveVersion
            };
        } catch (error) {
            // Handle custom error codes from transaction
            if (error.message === "GAME_NOT_FOUND") {
                throw new functions.https.HttpsError("not-found", "No active game found.");
            }
            if (error.message === "GAME_OVER") {
                throw new functions.https.HttpsError("failed-precondition", "Game is already over.");
            }
            if (error.message === "NOT_BOT_TURN") {
                throw new functions.https.HttpsError("failed-precondition", "Not bot's turn.");
            }
            if (error.message && error.message.startsWith("VERSION_MISMATCH:")) {
                const parts = error.message.split(":");
                throw new functions.https.HttpsError(
                    "aborted",
                    "Game state has changed. Please refresh to sync.",
                    { currentVersion: parseInt(parts[1]), expectedVersion: parseInt(parts[2]) }
                );
            }
            if (error instanceof functions.https.HttpsError) {
                throw error;
            }
            console.error("Bot shot error:", error);
            throw new functions.https.HttpsError(
                "internal",
                `Failed to process bot shot: ${error.message}`
            );
        }
    });

// ============================================================
// Cloud Function: processBotShotLocal
// Validates a pre-computed bot shot (for local CPU mode)
// The client computes the shot using local MCMC, server just validates
// ============================================================
exports.processBotShotLocal = functions
    .runWith({
        timeoutSeconds: 30,
        memory: "256MB"
    })
    .https.onCall(async (data, context) => {
        if (!context.auth) {
            throw new functions.https.HttpsError(
                "unauthenticated",
                "User must be authenticated."
            );
        }

        const userId = context.auth.uid;
        const { row, col, usedFallback, expectedVersion } = data;

        if (typeof row !== "number" || typeof col !== "number") {
            throw new functions.https.HttpsError(
                "invalid-argument",
                "Row and column are required."
            );
        }

        const db = admin.firestore();
        const gameRef = db.collection("secure_game_data").doc(userId);

        try {
            // Use transaction for atomic read-modify-write
            const result = await db.runTransaction(async (transaction) => {
                const gameDoc = await transaction.get(gameRef);
                
                if (!gameDoc.exists) {
                    throw new Error("GAME_NOT_FOUND");
                }

                const gameData = gameDoc.data();
                
                if (gameData.isGameOver) {
                    throw new Error("GAME_OVER");
                }

                if (gameData.currentTurn !== "bot") {
                    throw new Error("NOT_BOT_TURN");
                }

                // Check for stale version
                const currentVersion = gameData.moveVersion || 0;
                if (typeof expectedVersion === "number" && expectedVersion !== currentVersion) {
                    throw new Error(`VERSION_MISMATCH:${currentVersion}:${expectedVersion}`);
                }

                let shotKey = coordKey(row, col);
                let finalRow = row;
                let finalCol = col;

                // Ensure botShots array exists
                const botShots = gameData.botShots || [];

                // Check if already shot there - find random available cell
                if (botShots.includes(shotKey)) {
                    const available = [];
                    for (let r = 0; r < CONFIG.gridHeight; r++) {
                        for (let c = 0; c < CONFIG.gridWidth; c++) {
                            const key = coordKey(r, c);
                            if (!botShots.includes(key)) {
                                available.push({ r, c, key });
                            }
                        }
                    }
                    if (available.length > 0) {
                        const chosen = available[Math.floor(Math.random() * available.length)];
                        finalRow = chosen.r;
                        finalCol = chosen.c;
                        shotKey = chosen.key;
                    }
                }

                const newBotShots = [...botShots, shotKey];

                // Use SERVER-STORED player ships
                const playerShips = gameData.playerShips;
                const playerShipsMap = gameData.playerShipsMap;
                
                let isHit = playerShipsMap.hasOwnProperty(shotKey);
                let sunkShip = null;
                let isGameOver = false;
                let winner = null;

                if (isHit) {
                    const shipId = playerShipsMap[shotKey];
                    const ship = playerShips.find(s => s.id === shipId);
                    
                    if (ship) {
                        if (!ship.hits) ship.hits = [];
                        if (!ship.hits.includes(shotKey)) {
                            ship.hits.push(shotKey);
                        }
                        
                        if (ship.hits.length === ship.cells.length) {
                            ship.sunk = true;
                            sunkShip = { size: ship.cells.length, cells: ship.cells };
                        }
                    }

                    if (playerShips.every(s => s.sunk)) {
                        isGameOver = true;
                        winner = "bot";
                    }
                }

                const nextTurn = isHit && !isGameOver ? "bot" : "player";
                
                // Track fallback usage from client
                let botFallbackCount = gameData.botFallbackCount || 0;
                if (usedFallback) {
                    botFallbackCount++;
                }

                const newVersion = currentVersion + 1;
                transaction.update(gameRef, {
                    playerShips: playerShips,
                    botShots: newBotShots,
                    currentTurn: nextTurn,
                    isGameOver: isGameOver,
                    winner: winner,
                    botFallbackCount: botFallbackCount,
                    moveVersion: newVersion,
                    updatedAt: admin.firestore.FieldValue.serverTimestamp()
                });

                return {
                    row: finalRow,
                    col: finalCol,
                    hit: isHit,
                    sunk: sunkShip !== null,
                    sunkShip: sunkShip,
                    isGameOver: isGameOver,
                    winner: winner,
                    currentTurn: nextTurn,
                    usedLocalCPU: true,
                    moveVersion: newVersion,
                    gameData: gameData,
                    newBotShots: newBotShots,
                    botFallbackCount: botFallbackCount
                };
            });

            // Create game record after transaction commits
            if (result.isGameOver) {
                await createGameRecord(db, result.gameData, result.newBotShots.length, result.gameData.playerShots.length, result.winner, result.botFallbackCount);
                // Clear the bot cache for this game (cleanup, even though local CPU doesn't use it)
                clearCachedBot(userId);
            }

            return {
                row: result.row,
                col: result.col,
                hit: result.hit,
                sunk: result.sunk,
                sunkShip: result.sunkShip,
                isGameOver: result.isGameOver,
                winner: result.winner,
                currentTurn: result.currentTurn,
                usedLocalCPU: result.usedLocalCPU,
                moveVersion: result.moveVersion
            };
        } catch (error) {
            // Handle custom error codes from transaction
            if (error.message === "GAME_NOT_FOUND") {
                throw new functions.https.HttpsError("not-found", "No active game found.");
            }
            if (error.message === "GAME_OVER") {
                throw new functions.https.HttpsError("failed-precondition", "Game is already over.");
            }
            if (error.message === "NOT_BOT_TURN") {
                throw new functions.https.HttpsError("failed-precondition", "Not bot's turn.");
            }
            if (error.message && error.message.startsWith("VERSION_MISMATCH:")) {
                const parts = error.message.split(":");
                throw new functions.https.HttpsError(
                    "aborted",
                    "Game state has changed. Please refresh to sync.",
                    { currentVersion: parseInt(parts[1]), expectedVersion: parseInt(parts[2]) }
                );
            }
            if (error instanceof functions.https.HttpsError) {
                throw error;
            }
            console.error("Local bot shot error:", error);
            throw new functions.https.HttpsError(
                "internal",
                `Failed to process local bot shot: ${error.message}`
            );
        }
    });

// ============================================================
// Helper: Create game record and update user stats
// ============================================================
async function createGameRecord(db, gameData, botShotCount, playerShotCount, winner, botFallbackCount) {
    try {
        const userId = gameData.userId;
        const userEmail = gameData.userEmail;
        
        // Create game record with both start and end timestamps
        const gameRecord = {
            game_id: gameData.gameId,
            user_id: userId,
            user_email: userEmail,
            started_by: gameData.starter,
            winner: winner,
            player_shots: playerShotCount,
            bot_shots: botShotCount,
            bot_fallbacks: botFallbackCount,
            started_at: gameData.createdAt || admin.firestore.FieldValue.serverTimestamp(),
            ended_at: admin.firestore.FieldValue.serverTimestamp()
        };
        
        await db.collection("game_records").add(gameRecord);
        
        // Update user stats with points system
        const statsRef = db.collection("user_stats").doc(userId);
        const statsDoc = await statsRef.get();
        
        // Points: win = 2, loss = 1, every 20th game = +5 bonus
        const isWin = winner === "player";
        const isLoss = winner === "bot";
        const gamePoints = isWin ? 2 : (isLoss ? 1 : 0);
        
        if (statsDoc.exists) {
            const stats = statsDoc.data();
            const newTotalGames = (stats.total_games || 0) + 1;
            const newWins = (stats.wins || 0) + (isWin ? 1 : 0);
            const newLosses = (stats.losses || 0) + (isLoss ? 1 : 0);
            
            // Calculate bonus points for every 20th game
            const bonusPoints = (newTotalGames % 20 === 0) ? 5 : 0;
            const newPoints = (stats.points || 0) + gamePoints + bonusPoints;
            
            // Track total moves for wins and losses to calculate averages
            const prevTotalWinMoves = stats.total_win_moves || 0;
            const prevTotalLossMoves = stats.total_loss_moves || 0;
            const newTotalWinMoves = prevTotalWinMoves + (isWin ? playerShotCount : 0);
            const newTotalLossMoves = prevTotalLossMoves + (isLoss ? botShotCount : 0);
            
            // Calculate averages (with division-by-zero protection)
            const avgWinMoves = newWins > 0 ? (newTotalWinMoves / newWins) : 0;
            const avgLossMoves = newLosses > 0 ? (newTotalLossMoves / newLosses) : 0;
            
            await statsRef.update({
                user_email: userEmail, // Ensure email is always up to date
                total_games: newTotalGames,
                wins: newWins,
                losses: newLosses,
                win_rate: newTotalGames > 0 ? (newWins / newTotalGames) * 100 : 0,
                points: newPoints,
                total_win_moves: newTotalWinMoves,
                total_loss_moves: newTotalLossMoves,
                avg_win_moves: parseFloat(avgWinMoves.toFixed(1)),
                avg_loss_moves: parseFloat(avgLossMoves.toFixed(1)),
                last_updated_at: admin.firestore.FieldValue.serverTimestamp()
            });
        } else {
            // First game for this user
            const initialPoints = gamePoints;
            
            await statsRef.set({
                user_id: userId,
                user_email: userEmail,
                total_games: 1,
                wins: isWin ? 1 : 0,
                losses: isLoss ? 1 : 0,
                win_rate: isWin ? 100 : 0,
                points: initialPoints,
                total_win_moves: isWin ? playerShotCount : 0,
                total_loss_moves: isLoss ? botShotCount : 0,
                avg_win_moves: isWin ? playerShotCount : 0,
                avg_loss_moves: isLoss ? botShotCount : 0,
                last_updated_at: admin.firestore.FieldValue.serverTimestamp()
            });
        }
    } catch (error) {
        // Log error but don't throw - game is already marked as over
        // Admin can use recalculateUserStats to fix any inconsistencies
        console.error("Failed to create game record or update stats:", error);
    }
}

// ============================================================
// Cloud Function: revealBotShips
// Reveals bot ships after game is over
// ============================================================
exports.revealBotShips = functions
    .runWith({
        timeoutSeconds: 10,
        memory: "128MB"
    })
    .https.onCall(async (data, context) => {
        if (!context.auth) {
            throw new functions.https.HttpsError(
                "unauthenticated",
                "User must be authenticated."
            );
        }

        const userId = context.auth.uid;
        const db = admin.firestore();

        try {
            const gameDoc = await db.collection("secure_game_data").doc(userId).get();
            
            if (!gameDoc.exists) {
                throw new functions.https.HttpsError(
                    "not-found",
                    "No active game found."
                );
            }

            const gameData = gameDoc.data();
            
            if (!gameData.isGameOver) {
                throw new functions.https.HttpsError(
                    "failed-precondition",
                    "Game is not over yet."
                );
            }

            // Return bot ships now that game is over
            const botShips = gameData.visibleBotShips || gameData.botShips || [];
            return {
                botShips: botShips.map(ship => ({
                    cells: ship.cells || [],
                    size: (ship.cells || []).length
                }))
            };
        } catch (error) {
            if (error instanceof functions.https.HttpsError) {
                throw error;
            }
            console.error("Reveal error:", error);
            throw new functions.https.HttpsError(
                "internal",
                `Failed to reveal ships: ${error.message}`
            );
        }
    });

// ============================================================
// Cloud Function: deleteUserGames
// Deletes all games and related data for a specific user
// Admin only function - uses HTTP trigger with manual auth verification
// ============================================================
exports.deleteUserGames = functions
    .runWith({
        timeoutSeconds: 60,
        memory: "512MB"
    })
    .https.onRequest(async (req, res) => {
        // Handle CORS - restrict to your domain only
        const projectId = process.env.GCLOUD_PROJECT || process.env.GCP_PROJECT || 'YOUR_PROJECT_ID';
        const allowedOrigins = [
            `https://${projectId}.web.app`,
            `https://${projectId}.firebaseapp.com`,
            'http://localhost:5000',  // For local development
            'http://127.0.0.1:5000'
        ];
        const origin = req.headers.origin;
        if (allowedOrigins.includes(origin)) {
            res.set('Access-Control-Allow-Origin', origin);
        }
        res.set('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
        res.set('Access-Control-Allow-Headers', 'Content-Type, Authorization');
        
        // Handle preflight OPTIONS request
        if (req.method === 'OPTIONS') {
            res.status(204).send('');
            return;
        }

        console.log("=== deleteUserGames START ===");
        
        try {
            // Verify Firebase ID token from Authorization header
            const authHeader = req.headers.authorization;
            if (!authHeader || !authHeader.startsWith('Bearer ')) {
                console.log("ERROR: No auth token");
                res.status(401).json({ error: 'Unauthorized: No token provided' });
                return;
            }

            const idToken = authHeader.split('Bearer ')[1];
            let decodedToken;
            try {
                decodedToken = await admin.auth().verifyIdToken(idToken);
            } catch (authError) {
                console.log("ERROR: Invalid token", authError);
                res.status(401).json({ error: 'Unauthorized: Invalid token' });
                return;
            }

            const userEmail = decodedToken.email || '';
            console.log("Authenticated user email:", userEmail);
            
            // Check admin permission
            if (userEmail !== ADMIN_EMAIL) {
                console.log("ERROR: Not admin. Expected:", ADMIN_EMAIL, "Got:", userEmail);
                res.status(403).json({ error: 'Forbidden: Admin access required' });
                return;
            }

            // Get userId from request body
            const data = req.body.data || req.body;
            const targetUserId = data && data.userId;
            console.log("Target user ID:", targetUserId);
            
            if (!targetUserId || typeof targetUserId !== 'string') {
                console.log("ERROR: Invalid userId");
                res.status(400).json({ error: 'Bad Request: userId is required' });
                return;
            }

            const db = admin.firestore();
            const deletionSummary = {
                gameRecords: 0,
                secureGameData: 0,
                userStats: 0,
                total: 0
            };

            console.log("Starting deletion for user:", targetUserId);

            // Delete secure game data (if exists)
            console.log("Step 1: Checking secure game data...");
            const secureDataRef = db.collection('secure_game_data').doc(targetUserId);
            const secureDataDoc = await secureDataRef.get();
            if (secureDataDoc.exists) {
                await secureDataRef.delete();
                deletionSummary.secureGameData = 1;
                console.log("Deleted secure game data");
            } else {
                console.log("No secure game data found");
            }

            // Delete user stats (if exists)
            console.log("Step 2: Checking user stats...");
            const statsRef = db.collection('user_stats').doc(targetUserId);
            const statsDoc = await statsRef.get();
            if (statsDoc.exists) {
                await statsRef.delete();
                deletionSummary.userStats = 1;
                console.log("Deleted user stats");
            } else {
                console.log("No user stats found");
            }

            // Delete all game records for this user
            console.log("Step 3: Querying game records...");
            const gameRecordsSnap = await db.collection('game_records')
                .where('user_id', '==', targetUserId)
                .get();
            
            console.log(`Found ${gameRecordsSnap.size} game records to delete`);
            
            if (!gameRecordsSnap.empty) {
                // Delete in batches of 500 (Firestore limit)
                const docs = gameRecordsSnap.docs;
                for (let i = 0; i < docs.length; i += 500) {
                    const batch = db.batch();
                    const chunk = docs.slice(i, i + 500);
                    chunk.forEach(doc => {
                        batch.delete(doc.ref);
                    });
                    await batch.commit();
                    deletionSummary.gameRecords += chunk.length;
                    console.log(`Deleted batch of ${chunk.length} game records`);
                }
            }

            deletionSummary.total = 
                deletionSummary.gameRecords + 
                deletionSummary.secureGameData + 
                deletionSummary.userStats;

            console.log("=== deleteUserGames SUCCESS ===");
            console.log("Deletion summary:", deletionSummary);

            // Return in callable-like format for compatibility
            res.status(200).json({
                data: {
                    success: true,
                    userId: targetUserId,
                    deleted: deletionSummary
                }
            });
        } catch (error) {
            console.error("=== deleteUserGames ERROR ===");
            console.error("Error:", error);
            res.status(500).json({ 
                error: `Failed to delete user games: ${error.message || String(error)}` 
            });
        }
    });

// ============================================================
// Cloud Function: deleteGameRecords
// Deletes specific game records by document ID (Admin only)
// ============================================================
exports.deleteGameRecords = functions
    .runWith({
        timeoutSeconds: 60,
        memory: "256MB"
    })
    .https.onCall(async (data, context) => {
        // Verify authentication
        if (!context.auth) {
            throw new functions.https.HttpsError(
                "unauthenticated",
                "User must be authenticated."
            );
        }
        
        // Verify admin
        const userEmail = context.auth.token.email;
        if (userEmail !== ADMIN_EMAIL) {
            throw new functions.https.HttpsError(
                "permission-denied",
                "Only admin can delete game records."
            );
        }
        
        const { gameIds } = data;
        
        if (!gameIds || !Array.isArray(gameIds) || gameIds.length === 0) {
            throw new functions.https.HttpsError(
                "invalid-argument",
                "gameIds must be a non-empty array of document IDs."
            );
        }
        
        // Limit batch size to prevent timeout
        if (gameIds.length > 500) {
            throw new functions.https.HttpsError(
                "invalid-argument",
                "Cannot delete more than 500 records at once."
            );
        }
        
        const db = admin.firestore();
        
        try {
            // Delete in batches of 500 (Firestore limit)
            const batch = db.batch();
            let deletedCount = 0;
            
            for (const docId of gameIds) {
                if (typeof docId === 'string' && docId.length > 0) {
                    const docRef = db.collection("game_records").doc(docId);
                    batch.delete(docRef);
                    deletedCount++;
                }
            }
            
            await batch.commit();
            
            console.log(`Admin ${userEmail} deleted ${deletedCount} game records`);
            
            return {
                success: true,
                deleted: deletedCount,
                message: `Deleted ${deletedCount} game record(s). Run recalculateUserStats to update user statistics.`
            };
        } catch (error) {
            console.error("Failed to delete game records:", error);
            throw new functions.https.HttpsError(
                "internal",
                `Failed to delete game records: ${error.message}`
            );
        }
    });

// ============================================================
// Cloud Function: recalculateUserStats
// Recalculates stats for all users based on game_records (Admin only)
// ============================================================
exports.recalculateUserStats = functions
    .runWith({
        timeoutSeconds: 120,
        memory: "512MB"
    })
    .https.onCall(async (data, context) => {
        // Verify authentication
        if (!context.auth) {
            throw new functions.https.HttpsError(
                "unauthenticated",
                "Must be logged in to recalculate stats."
            );
        }

        // Verify admin
        const userEmail = context.auth.token.email;
        if (userEmail !== ADMIN_EMAIL) {
            throw new functions.https.HttpsError(
                "permission-denied",
                "Only admin can recalculate stats."
            );
        }

        try {
            const db = admin.firestore();
            
            // Fetch all game records ordered by timestamp
            const gamesSnap = await db.collection("game_records")
                .orderBy("ended_at", "asc")
                .get();
            
            // Group games by user_id and calculate all stats including points
            const userStats = new Map();
            
            gamesSnap.forEach(doc => {
                const game = doc.data();
                const userId = game.user_id;
                const userEmail = game.user_email;
                
                if (!userId) return;
                
                if (!userStats.has(userId)) {
                    userStats.set(userId, {
                        user_email: userEmail,
                        total_games: 0,
                        wins: 0,
                        losses: 0,
                        points: 0,
                        total_win_moves: 0,
                        total_loss_moves: 0
                    });
                }
                
                const stats = userStats.get(userId);
                stats.total_games++;
                
                // Update email if we have a newer one
                if (userEmail) {
                    stats.user_email = userEmail;
                }
                
                const isWin = game.winner === "player";
                const isLoss = game.winner === "bot";
                
                if (isWin) {
                    stats.wins++;
                    stats.total_win_moves += (game.player_shots || 0);
                } else if (isLoss) {
                    stats.losses++;
                    stats.total_loss_moves += (game.bot_shots || 0);
                }
                
                // Points: win = 2, loss = 1
                const gamePoints = isWin ? 2 : (isLoss ? 1 : 0);
                stats.points += gamePoints;
                
                // Bonus 5 points for every 20th game
                if (stats.total_games % 20 === 0) {
                    stats.points += 5;
                }
            });
            
            // Batch update all user stats
            const batch = db.batch();
            let updateCount = 0;
            
            for (const [userId, stats] of userStats) {
                const winRate = stats.total_games > 0 
                    ? (stats.wins / stats.total_games * 100).toFixed(1) 
                    : 0;
                
                const avgWinMoves = stats.wins > 0 
                    ? (stats.total_win_moves / stats.wins).toFixed(1) 
                    : 0;
                
                const avgLossMoves = stats.losses > 0 
                    ? (stats.total_loss_moves / stats.losses).toFixed(1) 
                    : 0;
                
                const statsRef = db.collection("user_stats").doc(userId);
                batch.set(statsRef, {
                    user_id: userId,
                    user_email: stats.user_email || '',
                    total_games: stats.total_games,
                    wins: stats.wins,
                    losses: stats.losses,
                    win_rate: parseFloat(winRate),
                    points: stats.points,
                    total_win_moves: stats.total_win_moves,
                    total_loss_moves: stats.total_loss_moves,
                    avg_win_moves: parseFloat(avgWinMoves),
                    avg_loss_moves: parseFloat(avgLossMoves),
                    last_recalculated: admin.firestore.FieldValue.serverTimestamp()
                });
                
                updateCount++;
            }
            
            await batch.commit();
            
            console.log(`Recalculated stats for ${updateCount} users`);
            
            return {
                success: true,
                usersUpdated: updateCount,
                totalGamesProcessed: gamesSnap.size
            };
            
        } catch (error) {
            console.error("Failed to recalculate stats:", error);
            throw new functions.https.HttpsError(
                "internal",
                `Failed to recalculate stats: ${error.message}`
            );
        }
    });
