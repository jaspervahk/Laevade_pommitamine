# Battleship vs AI

A Battleship web game where players compete against an MCMC-based AI bot. Built with Firebase (Hosting, Firestore, Cloud Functions) and a Python analysis toolkit.

## Features

- **Web app**: Play Battleship against an AI bot with Google Sign-In
- **MCMC bot**: Probabilistic ship placement sampling for optimal targeting
- **Offline support**: Games sync when back online
- **Admin dashboard**: View and export game statistics (for configured admin)
- **Python toolkit**: Run simulations, benchmarks, and placement analysis

## Project Structure

```
├── public/                 # Web app (Firebase Hosting)
│   ├── index.html          # Main single-page app
│   ├── firebase-config.js  # Firebase credentials (edit before deploy)
│   └── firebase-config.example.js
├── functions/              # Firebase Cloud Functions (Node.js bot logic)
├── battleship_bot/         # Python bot core (MCMC, board, game state)
├── analysis/              # Placement enumeration and sampling
├── demos/                  # Demo scripts and visualizations
├── tests/                  # Test and benchmark scripts
├── archive/                # Legacy/archived code
└── firestore.rules         # Firestore security rules
```

## Quick Start (Web App)

### 1. Firebase setup

1. Create a [Firebase project](https://console.firebase.google.com)
2. Enable Authentication (Google Sign-In) and Firestore
3. Copy `public/firebase-config.example.js` to `public/firebase-config.js`
4. Edit `public/firebase-config.js` with your project credentials from Firebase Console → Project Settings → Your apps
5. Edit `firestore.rules`: replace `YOUR_ADMIN_EMAIL` with your admin email
6. Edit `functions/index.js`: replace `YOUR_ADMIN_EMAIL` or set via `firebase functions:config:set admin.email="your@email.com"`
7. Edit `firebase.json`: replace `YOUR_PROJECT_ID` in the `site` field

### 2. Deploy

```bash
cd functions && npm install && cd ..
firebase use your-project-id
firebase deploy
```

### 3. Local development

```bash
firebase emulators:start --only hosting,firestore,auth
```

## Python Toolkit

### Requirements

```bash
pip install -r requirements.txt
```

### Run tests

```bash
python tests/test1_custom_placement.py
python tests/test2_bot_vs_bot.py
python tests/test_random_placements.py 100 2000 8 42
```

### Analysis scripts

- `run_bot_analysis.py` – Parallel bot analysis (100 placements × 10 games)
- `run_custom_placements.py` – Custom placement analysis
- `create_custom_placements.py` – Generate custom placements
- `visualize_single_game.py` – Visualize a single game

## Security Notes

- **Never commit** `public/firebase-config.js` with real credentials. The repo includes placeholder values.
- Add `public/firebase-config.js` to `.gitignore` if you store real keys locally.
- Configure Firebase API key restrictions in the Firebase Console (domain allowlist).
- Admin email is checked in Firestore rules and Cloud Functions; keep it private.

## License

MIT
