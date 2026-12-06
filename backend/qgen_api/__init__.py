"""
The Thai-QGen web server: a FastAPI JSON API (docs/api/openapi.yaml) with one background worker,
serving the built web app (frontend/dist) on the same origin.

The API covers the lesson library (upload, list, delete, a lesson's chunks), question sets (whole
lesson or topic, model preset, verifier on or off; live progress, then the items with their
checks, evidence, edits, regeneration, delete and restore, rerolls, practice links and exports)
and the inspector (what every stage produced and how long it took, with where to tune each
failing check), behind accounts with invite codes. Start it with `uv run qgen serve`;
backend/README.md says how to run it with the web app.

Modules: server (the app factory, middleware and serve()), routes (one router per contract tag),
schemas (request bodies), problems (error bodies), services (what the routes do to a library),
views (the JSON the routes answer), spa (the built web app), health (the model server probe),
worker (the one thread that calls the models), presets (the composer's choices), jobview (one
job's items with their sources), inspector (the inspector's JSON), exports and quizexports (DOCX,
CSV, JSON, Moodle XML, GIFT, quiz spreadsheets), access, accounts, spaces and limits (who may do
what), practice (the practice links' rate limit) and events (live progress as Server-Sent Events).
"""
