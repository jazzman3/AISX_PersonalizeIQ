"""Consistent SQLite online backup; contains personal data, encrypt and restrict access."""
import argparse,sqlite3,os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[1]/'.env')
p=argparse.ArgumentParser();p.add_argument('destination');p.add_argument('--source',default=os.getenv('PERSONALIZEIQ_DB','data/personalize.db'));a=p.parse_args()
src=Path(a.source).resolve();dst=Path(a.destination).resolve()
if not src.is_file():raise SystemExit('Source database missing')
if src==dst:raise SystemExit('Destination must differ from source')
dst.parent.mkdir(parents=True,exist_ok=True); fd=os.open(dst,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600); os.close(fd)
try:
    with sqlite3.connect(src.as_uri()+'?mode=ro',uri=True) as s,sqlite3.connect(dst) as d:
        s.backup(d)
        if d.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise RuntimeError('Integrity check failed')
except BaseException:
    dst.unlink(missing_ok=True);raise
print('Backup complete. Encrypt, restrict access, and track deletion obligations.')
