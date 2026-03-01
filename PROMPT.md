# Firebase Battleship Web App with Admin Dashboard - Implementation Prompt

## Project Overview
Build a Firebase-hosted Battleship web application where users play against an AI bot. The application must track all game results in Firestore and provide an admin dashboard for viewing and exporting all game data. **Critical requirement: Optimize for minimal Firestore reads/writes due to free tier limitations.**

---

## Core Requirements

### 1. Authentication
- Google Sign-In authentication (already configured in Firebase)
- Single admin user (configure in firestore.rules and functions/index.js)
- Admin check via email comparison in backend

### 2. Game Flow & Persistence
- **Client-side game engine** (existing `game-engine.js` works well)
- **Store active games in Firestore** so users can resume games after refresh/restart
- Store game state document with:
  - `user_id`, `user_email`, `user_name`
  - `game_id` (UUID)
  - `game_state` (serialized game engine state)
  - `started_at`, `last_updated_at`
  - `is_complete` (boolean)
- On game completion, write final result to `game_records` collection
- Clean up active game document after completion

### 3. User Dashboard Features
- **Stats Card:**
  - Total games played
  - Win rate (percentage)
- **Recent Games Card:**
  - Show last 10 completed games
  - Each entry shows: winner, winner's shot count, date
- Fetch from `game_records` filtered by `user_id`, ordered by `ended_at DESC`, limit 10

### 4. Admin Dashboard Features
- **Web Preview Table:**
  - Columns: Ended Date, User Email, Started By, Winner, Winner Shots, Loser Shots, Player Shots, Bot Shots
  - Sortable by date (default: newest first)
  - Mobile-responsive design
- **Export Functionality:**
  - CSV export (all game records)
  - JSON export (all game records)
  - Download button triggers export
- **Performance:**
  - Cache admin query results client-side (5 minutes)
  - Use Firestore pagination if >1000 games
  - Batch reads where possible

### 5. Firestore Data Structure

#### Collection: `active_games`
```javascript
{
  user_id: string,
  user_email: string,
  user_name: string,
  game_id: string,
  game_state: {
    // Serialized game engine state
    config: {...},
    starter: string,
    current_turn: string,
    player_shots: [...],
    bot_shots: [...],
    player_ships: [...],
    player_shot_count: number,
    bot_shot_count: number,
    is_over: boolean,
    winner: string | null
  },
  started_at: timestamp,
  last_updated_at: timestamp,
  is_complete: boolean
}
```

#### Collection: `game_records` (existing, enhance)
```javascript
{
  user_id: string,
  user_email: string,
  user_name: string,
  game_id: string,
  started_by: string,
  winner: string,
  winner_shots: number,
  loser_shots: number,
  player_shots: number,
  bot_shots: number,
  started_at: timestamp,
  ended_at: timestamp
}
```

#### Collection: `user_stats` (aggregate cache)
```javascript
{
  user_id: string,
  user_email: string,
  total_games: number,
  wins: number,
  losses: number,
  win_rate: number, // wins / total_games
  last_updated_at: timestamp
}
```

### 6. Performance Optimizations

#### Minimize Writes:
- Write active game only when:
  - Game starts (1 write)
  - Game state changes significantly (throttle to max once per 30 seconds)
  - Game completes (1 write to `game_records`, delete from `active_games`)
- Update `user_stats` atomically on game completion (1 write)
- Use Firestore transactions for stats updates to prevent race conditions

#### Minimize Reads:
- Cache admin query results client-side (5 min TTL)
- User stats: Read from `user_stats` collection (1 read) instead of querying all games
- Recent games: Query `game_records` with limit 10 (1 read, ~10 documents)
- Active game: Read from `active_games` on page load (1 read)
- Use Firestore composite index: `game_records` collection, fields: `user_id` (ASC), `ended_at` (DESC)

#### Batch Operations:
- Use Firestore batch writes for stats updates
- Admin export: Stream results instead of loading all at once

### 7. API Endpoints

#### New/Modified Endpoints:

```python
# Save/update active game state
POST /api/game/save_state
Body: { game_state: {...} }
- Throttle: max once per 30 seconds per user
- Write to active_games collection

# Load active game
GET /api/game/active
- Read from active_games collection for user
- Return game_state if exists

# Complete game and record result
POST /api/game/complete
Body: { final_results: {...} }
- Write to game_records
- Update user_stats (transaction)
- Delete from active_games

# Get user stats (optimized)
GET /api/stats
- Read from user_stats collection (1 read)
- Fallback to query if not exists

# Get user recent games
GET /api/games/recent?limit=10
- Query game_records filtered by user_id, ordered by ended_at DESC, limit 10

# Admin: Get all games (with caching)
GET /api/admin/games?limit=1000&offset=0
- Check cache first
- Query game_records ordered by ended_at DESC
- Return paginated results

# Admin: Export games
GET /api/admin/export?format=csv|json
- Stream all game_records
- Generate CSV/JSON response
```

### 8. Frontend Implementation

#### User Dashboard:
- Load stats from `/api/stats` (reads from `user_stats` - 1 read)
- Load recent games from `/api/games/recent` (1 read, 10 docs)
- Auto-save active game every 30 seconds (throttled)
- Resume active game on page load if exists

#### Admin Dashboard:
- Table with all games (paginated)
- Export buttons (CSV/JSON)
- Mobile-responsive table (horizontal scroll on mobile)
- Cache management (show cache indicator)

#### Mobile Optimization:
- Responsive tables (horizontal scroll)
- Touch-friendly buttons
- Optimized layouts for small screens
- Fast loading (minimize API calls)

### 9. Error Handling & Edge Cases
- Handle missing `user_stats` (compute on first access)
- Handle concurrent game saves (use Firestore transactions)
- Handle stale active games (cleanup after 24 hours)
- Handle export failures (show error, allow retry)
- Handle network failures (retry with exponential backoff)

### 10. Firestore Indexes Required

Create composite index:
- Collection: `game_records`
- Fields: `user_id` (ASC), `ended_at` (DESC)

Create single-field index:
- Collection: `active_games`
- Field: `user_id` (ASC)

### 11. Testing Considerations
- Test with 50+ games in database
- Test admin export with large datasets
- Test active game persistence/resume
- Test concurrent game saves
- Test mobile responsiveness
- Test Firestore quota limits (simulate high usage)

---

## Technical Stack
- Backend: FastAPI (Python)
- Frontend: Vanilla JavaScript (existing)
- Database: Firestore
- Hosting: Firebase Hosting
- Auth: Firebase Auth (Google)

---

## Success Criteria
1. ✅ Users can play games and resume after refresh
2. ✅ Users see accurate stats (total games, win rate) with minimal reads
3. ✅ Users see last 10 games with winner and shot counts
4. ✅ Admin can view all games in mobile-friendly table
5. ✅ Admin can export all games as CSV/JSON
6. ✅ Firestore operations minimized (target: <100 reads/day for typical usage)
7. ✅ Mobile-friendly UI throughout
8. ✅ Handles 50+ games/day without performance issues

---

## Implementation Priority
1. Active game persistence (save/load)
2. User stats aggregation (`user_stats` collection)
3. Recent games endpoint
4. Admin dashboard with export
5. Performance optimizations (caching, throttling)
6. Mobile optimization
7. Error handling and edge cases

---

## Questions to Ask During Implementation
- Firebase project ID and Firestore database name
- Current Firebase service account credentials path
- Preferred export format priority (CSV vs JSON)
- Any additional fields needed in game records

---

## Expected Usage
- ~10 users
- ~10-50 games per day
- Single admin: configure in firestore.rules
- Mobile-first usage (most users on phones)

---

## Firestore Free Tier Limits (to stay within)
- Daily reads: 50,000
- Daily writes: 20,000
- Daily deletes: 20,000
- Document size: 1MB max

**Target optimization:**
- Typical user session: ~5 reads (stats, recent games, active game)
- Game completion: ~3 writes (game_record, user_stats update, active_game delete)
- Admin view: ~1 read (cached for 5 min)
- Admin export: ~1 read (streamed)
