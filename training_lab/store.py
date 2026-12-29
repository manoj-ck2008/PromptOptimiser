"""Local workspace. A version of a note supersedes the entire topic in one project and branch."""
from contextlib import contextmanager
from datetime import datetime, timezone
import re
import sqlite3
import time
from contract import require, encode, parse, scrub, valid_text, sha, messages, packet

def instant(value=None):
    if value is None:
        return int(time.time()*1_000_000)
    d=datetime.fromisoformat(value.replace("Z","+00:00"))
    if d.tzinfo is None:
        require("T" not in value and " " not in value,"timestamp must include timezone")
        d=d.replace(tzinfo=timezone.utc)
    return int(d.timestamp()*1_000_000)

def check_name(v):
    require(isinstance(v,str) and re.fullmatch(r"[\w.-]{1,64}",v) and scrub(v)==v,"invalid scope or topic")

class Store:
    def __init__(self,path=":memory:",project="demo",branch="main"):
        check_name(project)
        check_name(branch)
        self.scope=(project,branch)
        self.db=sqlite3.connect(path,timeout=5,isolation_level=None)
        self.db.row_factory=sqlite3.Row
        self.db.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA busy_timeout=5000;
        PRAGMA secure_delete=ON;
        PRAGMA temp_store=MEMORY;
        CREATE TABLE IF NOT EXISTS notes (
        id INTEGER PRIMARY KEY AUTOINCREMENT, project TEXT, branch TEXT, topic TEXT, body TEXT,
        effective INTEGER, seen INTEGER, expires INTEGER, approved INTEGER, revoked INTEGER DEFAULT 0);
        CREATE INDEX IF NOT EXISTS notes_scope ON notes(project,branch,topic,effective DESC,id DESC);
        CREATE TABLE IF NOT EXISTS log (
        id INTEGER PRIMARY KEY AUTOINCREMENT, project TEXT, branch TEXT, session TEXT, parent INTEGER,
        kind TEXT, payload TEXT, digest TEXT, refs TEXT, created INTEGER);
        CREATE INDEX IF NOT EXISTS log_scope ON log(project,branch,session,id DESC);
        CREATE VIRTUAL TABLE IF NOT EXISTS temp.search USING fts5(body);
        """)

    def close(self):
        self.db.close()

    @contextmanager
    def write(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def add(self,topic,body,*,approved,effective=None,expires=None):
        check_name(topic)
        require(approved is True and valid_text(body) and body==scrub(body),"need an approved, clean note")
        at=instant(effective)
        end=instant(expires) if expires else None
        require(end is None or end>at,"inverted validity interval")
        with self.write():
            return self.db.execute("INSERT INTO notes(project,branch,topic,body,effective,seen,expires,approved) VALUES(?,?,?,?,?,?,?,1)",
                                   (*self.scope,topic,body,at,instant(),end)).lastrowid

    def revoke(self,note):
        with self.write():
            n=self.db.execute("UPDATE notes SET revoked=1,body='' WHERE project=? AND branch=? AND id=? AND revoked=0",
                              (*self.scope,note)).rowcount
            require(n==1,"no matching active source")
            for (session,) in self.db.execute("SELECT DISTINCT session FROM log WHERE project=? AND branch=?",self.scope).fetchall():
                last=self.head(session)
                if note in parse(last["refs"]):
                    self.append(session,last["id"],"withdrawn",{"reason":"source revoked"},[])

    def active(self,asof=None):
        t=instant(asof)
        # Rank only within the approved project and branch. Do not resurrect previous versions
        # when the winning version is revoked, expired or too long.
        return self.db.execute("""WITH versions AS (
           SELECT *,ROW_NUMBER() OVER (PARTITION BY topic ORDER BY effective DESC,id DESC) AS num
           FROM notes WHERE project=? AND branch=? AND effective<=? AND seen<=? AND approved=1)
           SELECT * FROM versions WHERE num=1 AND revoked=0 AND (expires IS NULL OR expires>?)
           ORDER BY effective DESC,id DESC""",(*self.scope,t,t,t)).fetchall()

    def compile(self,msg,history=(),files=(),topics=(),exclude=(),budget=1536,counter=None,asof=None,search=False):
        require(valid_text(msg) and budget>0,"bad request")
        cost=counter or (lambda x:len(encode(messages(x)).encode()))
        x=packet(msg,history,files)
        require(cost(x)<=budget,"visible request exceeds budget. Shorten it explicitly.")
        active=self.active(asof) if topics or search else []
        pool={r["topic"]:r for r in active if r["topic"] not in exclude}
        ranked=list(dict.fromkeys(topics))
        terms=re.findall(r"\w{3,}",scrub(msg))[:16]
        if search and terms:
            self.db.execute("DELETE FROM temp.search")
            try:
                self.db.executemany("INSERT INTO temp.search(rowid,body) VALUES(?,?)",
                    [(r["id"],r["topic"]+" "+r["body"]) for r in pool.values()])
                hits=self.db.execute("SELECT rowid FROM temp.search WHERE search MATCH ? ORDER BY rank,rowid DESC LIMIT 6",
                                     (" OR ".join('"'+t+'"' for t in terms),)).fetchall()
                ids={r["id"]:r["topic"] for r in pool.values()}
                ranked.extend(ids[r[0]] for r in hits if ids[r[0]] not in ranked)
            finally:
                self.db.execute("DELETE FROM temp.search")
        used=[]
        omit=[]
        notes=[]
        for topic in ranked:
            if topic not in pool:
                omit.append([topic,"unavailable or removed"])
                continue
            note=pool[topic]
            extra={"role":"approved","text":note["body"]}
            candidate=packet(msg,[*notes,extra,*history],files)
            if cost(candidate)>budget:
                omit.append([topic,"over budget"])
                continue
            notes.append(extra)
            used.append({"id":note["id"],"topic":topic,"effective_us":note["effective"]})
            x=candidate
        return x,{"project":self.scope[0],"branch":self.scope[1],"used":used,"omitted":omit,
                  "size":cost(x),"unit":"model input tokens" if counter else "serialized UTF-8 bytes"}

    def head(self,session):
        check_name(session)
        return self.db.execute("SELECT * FROM log WHERE project=? AND branch=? AND session=? ORDER BY id DESC LIMIT 1",
                               (*self.scope,session)).fetchone()

    def append(self,session,parent,kind,payload,refs):
        # Only called inside a writer transaction.
        digest=sha(payload["text"]) if kind=="draft" else sha(encode(payload))
        return self.db.execute("INSERT INTO log(project,branch,session,parent,kind,payload,digest,refs,created) VALUES(?,?,?,?,?,?,?,?,?)",
                (*self.scope,session,parent,kind,encode(payload),digest,encode(refs),instant())).lastrowid

    def transition(self,session,expected,kind,payload=None,refs=(),digest=None):
        require(kind in ("draft","withdrawn","mode_exit","restart","accept","revoke","ask"),"unrecognized action")
        with self.write():
            last=self.head(session)
            require((last["id"] if last else 0)==expected,"stale revision, reload the current draft")
            prior=last["kind"] if last else "restart"
            if kind=="restart":
                return self.append(session,expected,kind,{},[])
            if kind in ("withdrawn","mode_exit","revoke"):
                return self.append(session,expected,kind,{},[])
            require(prior not in ("withdrawn","mode_exit","revoke"),"restart the session first")
            inherited=parse(last["refs"]) if last else []
            dependencies=sorted(set(inherited)|set(refs))
            if dependencies:
                allowed={s["id"] for s in self.active()}
                require(set(dependencies)<=allowed,"stale sources. Withdraw or restart.")
            if kind=="accept":
                require(prior=="draft" and digest==last["digest"],"only the displayed draft may be accepted")
                return self.append(session,expected,"accepted",{"draft_id":expected,"sha256":digest},dependencies)
            require(payload and valid_text(payload["text"]) and scrub(encode(payload))==encode(payload),"invalid or sensitive text")
            return self.append(session,expected,kind,payload,dependencies)

    def accepted(self,session):
        last=self.head(session)
        require(last and last["kind"]=="accepted","no current acceptance")
        require(set(parse(last["refs"]))<={s["id"] for s in self.active()},"stale acceptance")
        item=self.db.execute("SELECT * FROM log WHERE project=? AND branch=? AND session=? AND id=?",
                             (*self.scope,session,last["parent"])).fetchone()
        draft=parse(item["payload"])["text"]
        require(sha(draft)==parse(last["payload"])["sha256"],"wording changed")
        return draft

    def forget(self,session):
        check_name(session)
        with self.write():
            self.db.execute("DELETE FROM log WHERE project=? AND branch=? AND session=?",(*self.scope,session))
