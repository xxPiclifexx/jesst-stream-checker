"""Jesst stream checker.

Runs on GitHub Actions (free for public repositories). Every ~90 seconds it:
  1. checks new Twitch, YouTube and Lichess links (players who pressed "Connect …" in Settings > Linked accounts)
  2. asks Twitch and YouTube which linked channels are live
  3. decides if each live stream is showing chess or Jesst:
       - the streamer is in a Jesst online game right now, or
       - the chess detector sees a chessboard on the stream picture, or
       - (before the detector has looked) Twitch category "Chess" / a title with chess or Jesst
  4. if a live stream stops showing chess, it stays listed for 18 minutes (offSince),
     then the Jesst site hides it. Jesst shows the streamer a countdown during that time.
Only these Firestore collections are written: streamers, lichessAcc, twitchLink / ytLink / lichessLink (deleted after use), config/checker.
"""
import ast, io, json, os, re, sys, time, xml.etree.ElementTree as ET

import requests

UA = {"User-Agent": "jesst-stream-checker/1.0 (+https://jesst.org)"}
CHESS_WORDS = re.compile(r"chess|jesst|ajedrez|schach|[ée]checs|xadrez|scacchi|szachy|satran[cç]|шахмат|체스|チェス|国际象棋", re.I)
EVERY = 90            # seconds between checks inside one run
DETECT_EVERY = 170    # seconds between detector looks at the same stream
MISSES_OFF = 3        # detector must miss the board this many times in a row before it counts as "not chess"
LIVE_WRITE_EVERY = 300  # rewrite a live streamer at least this often (keeps "checked" fresh); otherwise only on change
MODEL_URLS = [
    "https://huggingface.co/smallchess/smallvision/resolve/main/yolo26n-finetuned.onnx",
    "https://huggingface.co/scchess/smallvision/resolve/main/yolo26n-finetuned.onnx",
    "https://huggingface.co/AndrewSpano/2d-chess-ocr/resolve/main/yolo26n-finetuned.onnx",
]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- Firestore
class Store:
    """Small wrapper so tests can swap in a fake."""

    def __init__(self, db):
        self.db = db

    def all(self, col):
        return {d.id: d.to_dict() for d in self.db.collection(col).stream()}

    def live_games(self, since_ms):
        q = self.db.collection("live").where("upd", ">", since_ms)
        return [d.to_dict() for d in q.stream()]

    def get(self, col, i):
        d = self.db.collection(col).document(i).get()
        return d.to_dict() if d.exists else None

    def set(self, col, i, data, merge=True):
        self.db.collection(col).document(i).set(data, merge=merge)

    def delete(self, col, i):
        self.db.collection(col).document(i).delete()


def firestore_store():
    import firebase_admin
    from firebase_admin import credentials, firestore
    sa = os.environ.get("FIREBASE_SA", "").strip()
    if not sa:
        sys.exit("FIREBASE_SA secret is missing (paste the whole service-account JSON file into it).")
    firebase_admin.initialize_app(credentials.Certificate(json.loads(sa)))
    return Store(firestore.client())


# ---------------------------------------------------------------- chess detector
class Detector:
    """YOLO (ONNX) chessboard / piece detector. Works with end-to-end [1,N,6] and classic [1,4+C,A] outputs."""

    def __init__(self, path):
        import onnxruntime as ort
        self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inp = self.s.get_inputs()[0]
        self.inp = inp.name
        shp = inp.shape
        self.size = shp[2] if isinstance(shp[2], int) else 640
        names = {}
        try:
            meta = self.s.get_modelmeta().custom_metadata_map
            if "names" in meta:
                names = ast.literal_eval(meta["names"])
        except Exception:
            pass
        self.names = {int(k): str(v).lower() for k, v in names.items()}
        self.board = {k for k, v in self.names.items() if "board" in v}
        skip = ("board", "orient", "last", "move", "marker", "arrow", "highlight", "coord")
        self.pieces = {k for k, v in self.names.items() if not any(w in v for w in skip)}
        if not self.names:  # no metadata: assume class 0 is the board, the rest are pieces
            self.board, self.pieces = {0}, set(range(1, 64))

    def _prep(self, img):
        import numpy as np
        from PIL import Image
        img = img.convert("RGB")
        w, h = img.size
        r = self.size / max(w, h)
        nw, nh = max(1, int(w * r)), max(1, int(h * r))
        canvas = Image.new("RGB", (self.size, self.size), (114, 114, 114))
        canvas.paste(img.resize((nw, nh)), ((self.size - nw) // 2, (self.size - nh) // 2))
        a = np.asarray(canvas, dtype=np.float32) / 255.0
        return a.transpose(2, 0, 1)[None]

    def detect(self, img, conf=0.35):
        """Returns (board_seen, piece_count, best_board_score)."""
        import numpy as np
        out = self.s.run(None, {self.inp: self._prep(img)})[0]
        out = np.asarray(out)
        if out.ndim == 3 and out.shape[-1] in (6, 7) and out.shape[1] > out.shape[2]:
            rows = out[0]
            sc, cl = rows[:, 4], rows[:, 5].astype(int)
        else:
            a = out[0]
            if a.shape[0] < a.shape[1]:
                a = a.T  # -> [anchors, 4+C]
            cls = a[:, 4:]
            cl, sc = cls.argmax(1), cls.max(1)
        keep = sc >= conf
        cl, sc = cl[keep], sc[keep]
        bscore = float(max([s for c, s in zip(cl, sc) if c in self.board], default=0.0))
        npieces = int(sum(1 for c in cl if c in self.pieces))
        return (bscore >= conf or npieces >= 4), npieces, bscore


def load_detector():
    os.makedirs("model", exist_ok=True)
    path = "model/chess.onnx"
    urls = ([os.environ["MODEL_URL"]] if os.environ.get("MODEL_URL") else []) + MODEL_URLS
    if not os.path.exists(path) or os.path.getsize(path) < 100000:
        for u in urls:
            try:
                r = requests.get(u, headers=UA, timeout=60)
                if r.ok and len(r.content) > 100000:
                    open(path, "wb").write(r.content)
                    log("detector downloaded from", u)
                    break
                log("detector not at", u, r.status_code)
            except Exception as e:
                log("detector download failed", u, e)
    if not os.path.exists(path):
        return None
    try:
        d = Detector(path)
        log("detector ready, classes:", d.names or "unknown", "board ids", d.board)
        return d
    except Exception as e:
        log("detector could not load:", e)
        return None


def fetch_image(url):
    from PIL import Image
    r = requests.get(url, headers=UA, timeout=20)
    if not r.ok or len(r.content) < 2000:
        return None
    return Image.open(io.BytesIO(r.content))


# ---------------------------------------------------------------- Twitch
class Twitch:
    def __init__(self, cid, secret):
        self.cid, self.secret, self.tok, self.exp = cid, secret, None, 0

    def ok(self):
        return bool(self.cid and self.secret)

    def _token(self):
        if self.tok and time.time() < self.exp - 120:
            return self.tok
        r = requests.post("https://id.twitch.tv/oauth2/token", timeout=20,
                          data={"client_id": self.cid, "client_secret": self.secret, "grant_type": "client_credentials"})
        r.raise_for_status()
        j = r.json()
        self.tok, self.exp = j["access_token"], time.time() + j.get("expires_in", 3600)
        return self.tok

    def helix(self, path, params):
        for attempt in (0, 1):
            r = requests.get("https://api.twitch.tv/helix/" + path, params=params, timeout=20,
                             headers={"Client-Id": self.cid, "Authorization": "Bearer " + self._token()})
            if r.status_code == 401 and attempt == 0:
                self.tok = None
                continue
            r.raise_for_status()
            return r.json().get("data", [])
        return []

    def validate_user_token(self, token):
        r = requests.get("https://id.twitch.tv/oauth2/validate", headers={"Authorization": "OAuth " + token}, timeout=20)
        if r.status_code != 200:
            return None
        j = r.json()
        if j.get("client_id") != self.cid:
            return None
        return {"id": j.get("user_id"), "login": j.get("login")}

    def users(self, ids):
        return {u["id"]: u for u in self.helix("users", [("id", i) for i in ids])} if ids else {}

    def streams(self, ids):
        out = {}
        ids = list(ids)
        for k in range(0, len(ids), 100):
            for s in self.helix("streams", [("user_id", i) for i in ids[k:k + 100]] + [("first", "100")]):
                if s.get("type") == "live":
                    out[s["user_id"]] = s
        return out


# ---------------------------------------------------------------- YouTube
class YouTube:
    def __init__(self, key):
        self.key = key

    def ok(self):
        return bool(self.key)

    def api(self, path, params):
        r = requests.get("https://www.googleapis.com/youtube/v3/" + path, params={**params, "key": self.key}, timeout=20)
        r.raise_for_status()
        return r.json().get("items", [])

    def channel_id(self, handle):
        it = self.api("channels", {"part": "id,snippet", "forHandle": handle.lstrip("@")})
        return (it[0]["id"], it[0]["snippet"].get("title", "")) if it else (None, None)

    def recent_videos(self, chid):
        """Newest videos from the channel's public feed (free, no API quota)."""
        r = requests.get("https://www.youtube.com/feeds/videos.xml", params={"channel_id": chid}, headers=UA, timeout=20)
        if not r.ok:
            return []
        ns = {"a": "http://www.w3.org/2005/Atom", "yt": "http://www.youtube.com/xml/schemas/2015"}
        root = ET.fromstring(r.content)
        return [e.findtext("yt:videoId", namespaces=ns) for e in root.findall("a:entry", ns)][:5]

    def live_of(self, vids):
        """{video_id: item} for videos that are live right now (1 quota unit per 50 videos)."""
        out = {}
        vids = [v for v in vids if v]
        for k in range(0, len(vids), 50):
            for it in self.api("videos", {"part": "snippet,liveStreamingDetails", "id": ",".join(vids[k:k + 50])}):
                if it.get("snippet", {}).get("liveBroadcastContent") == "live":
                    out[it["id"]] = it
        return out


# ---------------------------------------------------------------- the check
class Checker:
    def __init__(self, store, tw, yt, det, now=time.time):
        self.st, self.tw, self.yt, self.det, self.now = store, tw, yt, det, now
        self.cache, self.cache_at = {}, 0
        self.last_write, self.last_detect, self.feed_at, self.feed = {}, {}, {}, {}
        self.names = {}
        self.msgs = []
        self.vod_at = {}

    def ms(self):
        return int(self.now() * 1000)

    def jname(self, uid):
        if not uid:
            return ""
        if uid not in self.names:
            u = self.st.get("users", uid) or {}
            self.names[uid] = u.get("name", "")
        return self.names[uid]

    def streamers(self, force=False):
        if force or self.now() - self.cache_at > 300:
            self.cache, self.cache_at = self.st.all("streamers"), self.now()
        return self.cache

    def write(self, sid, data):
        self.st.set("streamers", sid, data)
        self.cache.setdefault(sid, {}).update(data)
        self.last_write[sid] = self.now()

    # profile pictures for the linked-account cards (fills in any that are missing, once per run)
    def backfill_pics(self):
        try:
            S = self.streamers(force=True)
            tw = [(sid, s) for sid, s in S.items() if s.get("plat") == "twitch" and not s.get("pic") and s.get("chId")]
            if tw and self.tw.ok():
                for k in range(0, len(tw), 100):
                    U = self.tw.users([s["chId"] for _, s in tw[k:k + 100]])
                    for sid, s in tw[k:k + 100]:
                        pic = (U.get(s["chId"]) or {}).get("profile_image_url", "")
                        if pic:
                            self.st.set("streamers", sid, {"pic": pic})
                            self.cache.setdefault(sid, {})["pic"] = pic
            yt = [(sid, s) for sid, s in S.items() if s.get("plat") == "youtube" and not s.get("pic") and s.get("chId")]
            if yt and self.yt.ok():
                for k in range(0, len(yt), 50):
                    items = self.yt.api("channels", {"part": "snippet", "id": ",".join(s["chId"] for _, s in yt[k:k + 50])})
                    pics = {i["id"]: ((i["snippet"].get("thumbnails") or {}).get("default") or {}).get("url", "") for i in items}
                    for sid, s in yt[k:k + 50]:
                        if pics.get(s["chId"]):
                            self.st.set("streamers", sid, {"pic": pics[s["chId"]]})
                            self.cache.setdefault(sid, {})["pic"] = pics[s["chId"]]
        except Exception as e:
            log("pictures:", e)

    # 1. Twitch links
    def process_links(self):
        if not self.tw.ok():
            return
        links = self.st.all("twitchLink")
        if not links:
            return
        for uid, l in links.items():
            try:
                who = self.tw.validate_user_token(l.get("token", ""))
                if not who or not who.get("id"):
                    log("twitch link for", uid, "is not valid, removed")
                    self.st.delete("twitchLink", uid)
                    continue
                info = self.tw.users([who["id"]]).get(who["id"], {})
                sid = "tw_" + who["id"]
                for oid, o in list(self.streamers(force=True).items()):  # one Twitch account per Jesst account, one owner per Twitch account
                    if o.get("plat") == "twitch" and oid != sid and o.get("uid") == uid:
                        self.st.delete("streamers", oid)
                        self.cache.pop(oid, None)
                old = self.cache.get(sid, {})
                self.write(sid, {"plat": "twitch", "ch": who["login"], "chId": who["id"], "name": info.get("display_name") or who["login"], "pic": info.get("profile_image_url", ""),
                                 "uid": uid, "jname": self.jname(uid) or l.get("name", ""), "live": old.get("live", False),
                                 "onChess": old.get("onChess", False), "offSince": old.get("offSince", 0), "title": old.get("title", ""),
                                 "game": old.get("game", ""), "vid": "", "checked": self.ms(), "last": old.get("last", 0), "t": self.ms()})
                self.st.delete("twitchLink", uid)
                log("linked twitch", who["login"], "to", uid)
            except Exception as e:
                log("link error", uid, e)

    def process_yt_links(self):
        """Players who pressed Connect YouTube: confirm the Google login belongs to our app, read THEIR channel, link it."""
        links = self.st.all("ytLink")
        if not links:
            return
        cid = (self.st.get("config", "google") or {}).get("clientId", "")
        for uid, l in links.items():
            try:
                tok = l.get("token", "")
                info = requests.get("https://oauth2.googleapis.com/tokeninfo", params={"access_token": tok}, timeout=20)
                j = info.json() if info.ok else {}
                if not info.ok or (cid and j.get("aud") != cid and j.get("azp") != cid) or "youtube" not in j.get("scope", ""):
                    log("youtube link for", uid, "is not valid, removed")
                    self.st.delete("ytLink", uid)
                    continue
                r = requests.get("https://www.googleapis.com/youtube/v3/channels", params={"part": "id,snippet", "mine": "true"},
                                 headers={"Authorization": "Bearer " + tok}, timeout=20)
                items = r.json().get("items", []) if r.ok else []
                if not items:
                    log("youtube link for", uid, "has no channel")
                    self.st.delete("ytLink", uid)
                    continue
                ch = items[0]
                sid = "yt_" + ch["id"]
                for oid, o in list(self.streamers(force=True).items()):
                    if o.get("plat") == "youtube" and oid != sid and o.get("uid") == uid:
                        self.st.delete("streamers", oid)
                        self.cache.pop(oid, None)
                old = self.cache.get(sid, {})
                self.write(sid, {"plat": "youtube", "ch": ch["id"], "chId": ch["id"], "name": ch["snippet"].get("title", ""), "pic": ((ch["snippet"].get("thumbnails") or {}).get("default") or {}).get("url", ""),
                                 "uid": uid, "jname": self.jname(uid) or l.get("name", ""), "live": old.get("live", False),
                                 "onChess": old.get("onChess", False), "offSince": old.get("offSince", 0), "title": old.get("title", ""),
                                 "game": "", "vid": old.get("vid", ""), "checked": self.ms(), "last": old.get("last", 0), "t": self.ms()})
                self.st.delete("ytLink", uid)
                log("linked youtube", ch["snippet"].get("title"), "to", uid)
            except Exception as e:
                log("youtube link error", uid, e)

    def process_lichess_links(self):
        """Players who pressed Connect Lichess: confirm whose account the token belongs to, save it, revoke the token."""
        links = self.st.all("lichessLink")
        for uid, l in links.items():
            tok = l.get("token", "")
            try:
                r = requests.get("https://lichess.org/api/account", headers={**UA, "Authorization": "Bearer " + tok}, timeout=20)
                if r.status_code in (401, 403):
                    log("lichess link for", uid, "is not valid, removed")
                    self.st.delete("lichessLink", uid)
                    continue
                if not r.ok:
                    continue  # Lichess busy: try again next round
                a = r.json()
                lid, name = a.get("id"), a.get("username")
                if not lid:
                    self.st.delete("lichessLink", uid)
                    continue
                for oid, o in self.st.all("lichessAcc").items():  # one Jesst account per Lichess account
                    if oid != uid and o.get("id") == lid:
                        self.st.delete("lichessAcc", oid)
                self.st.set("lichessAcc", uid, {"id": lid, "username": name, "t": self.ms()}, merge=False)
                self.st.delete("lichessLink", uid)
                try:
                    requests.delete("https://lichess.org/api/token", headers={**UA, "Authorization": "Bearer " + tok}, timeout=20)
                except Exception:
                    pass
                log("linked lichess", name, "to", uid)
            except Exception as e:
                log("lichess link error", uid, e)

    # 2 + 3 + 4. live status and chess check
    def decide(self, sid, s, live, title, game, thumb, in_jesst, twitch_chess):
        now_ms = self.ms()
        upd = {"live": bool(live)}
        misses, seen = s.get("misses", 0), s.get("board", None)
        if live:
            upd.update(title=title[:140], game=game[:60], last=now_ms)
            if self.det and thumb and self.now() - self.last_detect.get(sid, 0) >= DETECT_EVERY:
                self.last_detect[sid] = self.now()
                try:
                    img = fetch_image(thumb)
                    if img is not None:
                        seen, npieces, bs = self.det.detect(img)
                        misses = 0 if seen else misses + 1
                        upd.update(board=bool(seen), misses=misses)
                        log(sid, "board" if seen else "no board", "pieces", npieces, "score %.2f" % bs)
                except Exception as e:
                    log("detector error", sid, e)
            text = twitch_chess or bool(CHESS_WORDS.search(title + " " + game))
            if in_jesst:
                on = True
            elif self.det:
                on = misses < MISSES_OFF and (text or seen is True)
            else:
                on = text
            upd["onChess"] = bool(on)
            upd["offSince"] = 0 if on else (s.get("offSince") or now_ms)
        else:
            upd.update(onChess=False, offSince=0, misses=0, board=None)
        changed = any(s.get(k) != v for k, v in upd.items() if k not in ("last",))
        if changed or (live and self.now() - self.last_write.get(sid, 0) >= LIVE_WRITE_EVERY) or (not s.get("checked")):
            upd["checked"] = now_ms
            self.write(sid, upd)

    def find_vod(self, sid, s, x):
        """The recording of the broadcast that is live right now (lets viewers rewind). Checked every ~10 minutes."""
        if s.get("vod") and self.now() - self.vod_at.get(sid, 0) < 600:
            return
        self.vod_at[sid] = self.now()
        try:
            v = self.tw.helix("videos", [("user_id", s["chId"]), ("type", "archive"), ("first", "1")])
            vid, vat = "", 0
            if v:
                from datetime import datetime
                started = datetime.fromisoformat(x.get("started_at", "").replace("Z", "+00:00")).timestamp() if x.get("started_at") else 0
                made = datetime.fromisoformat(v[0].get("created_at", "").replace("Z", "+00:00")).timestamp() if v[0].get("created_at") else 0
                if made and (not started or made >= started - 900):
                    vid, vat = v[0]["id"], int(made * 1000)
            if vid != s.get("vod", ""):
                self.write(sid, {"vod": vid, "vodAt": vat})
        except Exception as e:
            log("vod lookup failed", sid, e)

    def jesst_players(self):
        uids = set()
        try:
            for g in self.st.live_games(self.ms() - 120000):
                if not g.get("res"):
                    uids.update(u for u in (g.get("wu"), g.get("bu")) if u)
        except Exception as e:
            log("live games read failed", e)
        return uids

    def check_once(self):
        S = self.streamers()
        in_game = self.jesst_players()
        # Twitch
        tw = {sid: s for sid, s in S.items() if s.get("plat") == "twitch" and s.get("chId")}
        if tw and self.tw.ok():
            try:
                live = self.tw.streams([s["chId"] for s in tw.values()])
                for sid, s in tw.items():
                    x = live.get(s["chId"])
                    thumb = x and (x.get("thumbnail_url", "").replace("{width}", "640").replace("{height}", "360") + "?t=%d" % int(self.now()))
                    self.decide(sid, s, bool(x), (x or {}).get("title", ""), (x or {}).get("game_name", ""), thumb,
                                s.get("uid") in in_game, bool(x and x.get("game_name", "").lower() == "chess"))
                    if x:
                        self.cache[sid]["viewers"] = x.get("viewer_count")
                        self.find_vod(sid, s, x)
                    elif s.get("vod"):
                        self.write(sid, {"vod": "", "vodAt": 0})
            except Exception as e:
                self.msgs.append("Twitch error: %s" % e)
                log("twitch error", e)
        # YouTube
        yt = {sid: s for sid, s in S.items() if s.get("plat") == "youtube"}
        if yt and self.yt.ok():
            try:
                for sid, s in yt.items():
                    if not s.get("chId") and s.get("ch"):
                        cid, title = self.yt.channel_id(s["ch"])
                        if cid:
                            self.write(sid, {"chId": cid, "name": s.get("name") or title})
                            s = self.cache[sid]
                vids = {}
                for sid, s in yt.items():
                    s = self.cache.get(sid, s)
                    if not s.get("chId"):
                        continue
                    if self.now() - self.feed_at.get(sid, 0) > 240 or s.get("live"):
                        self.feed[sid] = self.yt.recent_videos(s["chId"])
                        self.feed_at[sid] = self.now()
                    for v in self.feed.get(sid, []):
                        vids[v] = sid
                live = self.yt.live_of(list(vids)) if vids else {}
                by = {}
                for v, it in live.items():
                    by.setdefault(vids[v], (v, it))
                for sid, s in yt.items():
                    s = self.cache.get(sid, s)
                    v, it = by.get(sid, (None, None))
                    sn = (it or {}).get("snippet", {})
                    self.decide(sid, s, bool(it), sn.get("title", ""), "", v and "https://i.ytimg.com/vi/%s/hqdefault_live.jpg?t=%d" % (v, int(self.now())),
                                s.get("uid") in in_game, False)
                    if it:
                        if self.cache[sid].get("vid") != v:
                            self.write(sid, {"vid": v})
                        self.cache[sid]["viewers"] = (it.get("liveStreamingDetails") or {}).get("concurrentViewers")
            except Exception as e:
                self.msgs.append("YouTube error: %s" % e)
                log("youtube error", e)

    def heartbeat(self):
        msg = []
        if not self.tw.ok():
            msg.append("Twitch secrets missing")
        if not self.yt.ok():
            msg.append("YouTube key missing")
        msg += self.msgs[-2:]
        self.st.set("config", "checker", {"at": self.ms(), "detector": bool(self.det), "msg": "; ".join(msg)[:200]})
        self.msgs = []


def main():
    store = firestore_store()
    tw = Twitch(os.environ.get("TWITCH_CLIENT_ID", "").strip(), os.environ.get("TWITCH_CLIENT_SECRET", "").strip())
    yt = YouTube(os.environ.get("YOUTUBE_API_KEY", "").strip())
    det = load_detector()
    c = Checker(store, tw, yt, det)
    end = time.time() + int(os.environ.get("RUN_SECONDS", "270"))
    beat = 0
    c.backfill_pics()
    while True:
        t0 = time.time()
        c.process_links()
        c.process_yt_links()
        c.process_lichess_links()
        c.check_once()
        if time.time() - beat > 280:
            c.heartbeat()
            beat = time.time()
        log("checked", len(c.cache), "streamers")
        if time.time() + EVERY > end:
            break
        time.sleep(max(5, EVERY - (time.time() - t0)))


if __name__ == "__main__":
    main()
