"""Replay fidelity and live controls for the defence viewer."""
import json
import unittest
from demo import ROOT, Session, page, replay_frames


class DemoTests(unittest.TestCase):
    def test_export(self):
        html = page()
        self.assertNotIn(b'/*RECORDING*/',html)
        self.assertIn(b'server=false',html)
        self.assertIn(b'server=true',page(True))

    def test_recording_matches_live(self):
        session = Session(91,42)
        recording = (ROOT/'runs/map_single_91/world0.jsonl').read_text().splitlines()
        for x, expected in zip(recording, replay_frames(), strict=True):
            f = session.advance('normal')
            f.pop('mode')
            self.assertEqual(f,expected)
            source = json.loads(x)
            for key in ('positions','moves','history','food','incoming'):
                self.assertEqual(f[key],source[key])
            for i in source['events'].get('caught',[])+source['events'].get('hunger',[]):
                self.assertEqual(f['messages'][i],0)
            if f['tick'] < 599:
                self.assertEqual(f['messages'],session.world.env._prev_msg[0].tolist())

    def test_tabs_keep_separate_histories(self):
        from demo import HTTPServer, Viewer
        from threading import Thread
        from urllib.request import Request, urlopen
        with HTTPServer(('127.0.0.1', 0), Viewer) as server:
            server.url = f'http://127.0.0.1:{server.server_port}'
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for tick in range(3):
                    for seed in (91, 92):
                        data = dict(view=str(seed), tick=tick, model=42, seed=seed, mode='normal')
                        req = Request(server.url+'/step', json.dumps(data).encode(),
                                      headers={'Origin':server.url})
                        with urlopen(req, timeout=10) as r:
                            result = json.load(r)
                        self.assertEqual(result['tick'], tick)
                        if seed == 91:
                            self.assertEqual(result['positions'], list(replay_frames())[tick]['positions'])
            finally:
                server.shutdown()
                thread.join()

    def test_reverse_language_and_mute(self):
        session = Session(91,37)
        self.assertEqual(session.world.food_code.item(),2)
        for _ in range(12):
            self.assertFalse(any(session.advance('mute')['messages']))
