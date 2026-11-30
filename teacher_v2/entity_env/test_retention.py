import json
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from .retention import TrainingReceipts

class RetentionTests(unittest.TestCase):
    def test_replay_is_rejected_and_only_acknowledged_reply_is_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            transport=SimpleNamespace(root=root,session=uuid.uuid4().hex,owner=uuid.uuid4().hex)
            base=SimpleNamespace(transport=transport,receipts={},execute=lambda *args,**kwargs:None)
            receipts=TrainingReceipts(base)
            previous=root/"historical.json"
            previous.write_text("preserve")
            key=receipts.key()
            receipts.execute("restart",key)
            sid=uuid.uuid4().hex
            reply=root/f"{transport.session}-{sid}.json"
            reply.write_text("{}")
            info=dict(episode_id="test",scene="test",score=0,snapshot_id=sid)
            receipts.accepted("restart",info,0,False,False)
            self.assertFalse(reply.exists())
            self.assertEqual(previous.read_text(),"preserve")
            with self.assertRaises(ValueError):receipts.execute("restart",key)
            receipts.finish("closed")
            self.assertEqual(json.loads(receipts.summary.read_text())["event"],"closed")
