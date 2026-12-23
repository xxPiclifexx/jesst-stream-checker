JESST STREAM CHECKER - setup (about 20 minutes, one time, free)
==================================================================

What it does
------------
This little program runs on GitHub's computers for free (forever, as long as the
repository is PUBLIC). About every 90 seconds it:
  - links Twitch accounts that players connected on Jesst (Settings > Social, or the Streamers page)
  - checks which linked Twitch channels and which YouTube channels you added are live
  - checks if the stream is showing chess or Jesst (chess detector + Twitch "Chess" category + title,
    or the streamer is playing an online Jesst game right now)
  - if a live stream stops showing chess, it stays on the Streamers page for 18 minutes,
    then it is taken off. If the streamer has Jesst open they see a countdown.
Your secret keys are stored in GitHub "Secrets". They are never shown in the code,
even though the repository is public.


STEP 1 - Put this folder on GitHub
----------------------------------
1. Make a free account at https://github.com (if you don't have one).
2. Click the + (top right) > New repository.
   Name: jesst-stream-checker     Choose: PUBLIC (must be public to be free)     Create.
3. On the new repository page click "uploading an existing file".
4. Drag EVERYTHING from this folder in (checker.py, requirements.txt, README.txt
   and the .github folder). Click "Commit changes".
   Tip: the ".github" folder is hidden on some computers. On Windows, in File Explorer
   click View > Show > Hidden items. Make sure .github/workflows/check.yml was uploaded.


STEP 2 - Firebase key (lets the checker update your site)
---------------------------------------------------------
1. Go to https://console.firebase.google.com > your Jesst project (chess-46d54).
2. Gear icon > Project settings > Service accounts > "Generate new private key" > Generate.
   A .json file downloads. KEEP IT PRIVATE (it is like a password).
3. On GitHub, in your jesst-stream-checker repository: Settings > Secrets and variables > Actions
   > New repository secret.
   Name: FIREBASE_SA
   Secret: open the .json file in Notepad, copy ALL of it, paste it here. Add secret.
(This works on Firebase's free Spark plan. No card needed.)


STEP 3 - Twitch app (lets players link Twitch like on chess.com)
----------------------------------------------------------------
1. Go to https://dev.twitch.tv/console and log in with Twitch (turn on 2-factor if it asks).
2. Applications > Register Your Application.
   Name: Jesst (any name)
   OAuth Redirect URLs: https://chess-46d54.web.app/
   Category: Website Integration      Client Type: Confidential      Create.
3. Click Manage on the app. Copy the Client ID. Click "New Secret" and copy the secret.
4. On GitHub add two more secrets (same place as step 2):
   TWITCH_CLIENT_ID      = the Client ID
   TWITCH_CLIENT_SECRET  = the secret
5. On Jesst (signed in as Tipy) open Watch > Streamers, scroll to "Owner: streamers",
   paste the Client ID in "Twitch Client ID" and press Save.
   (The Client ID is not secret. The Client SECRET only goes on GitHub, never on Jesst.)


STEP 4 - YouTube key (for the YouTube channels you add)
-------------------------------------------------------
1. Go to https://console.cloud.google.com and pick your Firebase project at the top.
2. Search "YouTube Data API v3" > Enable. (Free, no billing needed.)
3. APIs & Services > Credentials > Create credentials > API key. Copy it.
   (Optional but good: Edit the key > API restrictions > Restrict key > YouTube Data API v3.)
4. On GitHub add the secret:   YOUTUBE_API_KEY = the key
5. On Jesst: Watch > Streamers > Owner box > "Add a YouTube channel". Paste the channel link
   (youtube.com/@name) and, if they have one, their Jesst username.


STEP 5 - Turn it on
-------------------
1. On GitHub open the "Actions" tab of the repository. If it asks, click
   "I understand my workflows, go ahead and enable them".
2. Click "Jesst stream checker" on the left > "Run workflow" > Run workflow.
3. Wait 1-2 minutes, click the run to see what it printed.
4. On Jesst, the Owner box on the Streamers page should now say "Stream checker: last ran 0 min ago".
After that it runs by itself every 5 minutes, all day, every day.


Notes
-----
- Free forever: GitHub doesn't charge for Actions on public repositories. If GitHub ever changes
  that, nothing breaks on your site; the Streamers page just stops updating.
- GitHub pauses schedules on repositories with no changes for 60 days. The checker makes a tiny
  automatic change every ~40 days so this never happens.
- GitHub's schedule can run a few minutes late when GitHub is busy. Streams can take up to ~5 minutes
  to show up or disappear.
- Chess detector: the checker downloads a free, ready-trained chessboard detector (YOLO, MIT license,
  by Andreas Spanopoulos) from Hugging Face the first time it runs, and keeps it. If it can't get it,
  the Owner box says "chess detector off" and the checker uses the Twitch "Chess" category and the
  stream title instead. If you have the model file somewhere else, add a secret MODEL_URL with a
  direct download link to a .onnx file.
- Firebase free limits: the checker only writes when something changes (plus once every 5 minutes
  for live streams), so it stays far below Firebase's free daily limits.
