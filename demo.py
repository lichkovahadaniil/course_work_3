"""Self-contained replay export and optional loopback simulation."""
from collections import OrderedDict
import argparse
import json
from pathlib import Path
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

ROOT = Path(__file__).resolve().parent


def delivered(frame, wolf_starved):
    """The journal stores attempted actions. Death cancels a transmission."""
    ev = frame['events']
    removed = set(ev.get('caught', [])) | set(ev.get('hunger', []))
    if wolf_starved:
        removed.add(6)
    for i in removed:
        frame['messages'][i] = 0
    for key in ('invitations', 'warnings'):
        if key in ev:
            ev[key] = [i for i in ev[key] if i not in removed]
            if not ev[key]:
                del ev[key]
    return frame


def replay_frames():
    # This recorded world has one predator, initially age 0, wolf_limit=60.
    age = 0
    for line in (ROOT/'runs/map_single_91/world0.jsonl').read_text().splitlines():
        frame = json.loads(line)
        age = 0 if frame['events'].get('caught') else age + 1
        yield delivered(frame, age == 60)
        if age == 60:
            age = 0


def page(live=False):
    frames = list(replay_frames())
    assert len(frames) == 600 and all(x['tick'] == t for t,x in enumerate(frames))
    for t, key, agent in ((19,'survived_warning',3),(439,'caught_after_lure',1),(454,'ate_near_call',5)):
        assert agent in frames[t]['events'][key]
    return (ROOT/'demo.html.in').read_text(encoding='utf-8-sig').replace(
        '/*RECORDING*/[]',json.dumps(frames,separators=(',',':'))).replace(
        '/*SERVER*/false',json.dumps(live)).encode('utf8')


class Session:
    def __init__(self, seed, model):
        from ecosystem_eval import Control
        import torch
        torch.set_num_threads(1)
        self.world = Control('normal',seed=seed,hare_seed=model,steps=600)

    def advance(self, mode):
        from ecosystem_run import snapshot
        w = self.world
        w.mode = mode
        before = snapshot(w)
        t = w.env.elapsed_steps
        events, _, info = w.step()
        frame = dict(tick=t, **before, moves=w.moves[0].tolist(),
                    messages=w.messages[0].tolist(), incoming=w.incoming[0].tolist(),
                    events={k:v[0].nonzero().flatten().tolist()
                            for k,v in events.items() if v[0].any()}, mode=mode)
        return delivered(frame, bool(info.starved[0, -1]))


class Viewer(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_data(self, data, mime):
        self.send_response(200)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/':
            self.send_data(self.server.html,'text/html')
        else:
            self.send_error(404)

    def do_POST(self):
        if self.headers.get('Origin') != self.server.url or self.path != '/step':
            return self.send_error(403)
        try:
            d = json.loads(self.rfile.read(min(int(self.headers['Content-Length']),512)))
            if d['mode'] not in ('normal','no_hares','no_wolf','mute','swap_hares','random_wolf'):
                raise ValueError()
            key = d['view']
            if not isinstance(key, str) or len(key)>64:
                raise ValueError()
            if not hasattr(self.server, 'sessions'):
                self.server.sessions = OrderedDict()
            sessions = self.server.sessions
            if d['tick'] == 0:
                if d['model'] not in (42,37) or not 0 <= d['seed'] <= 999999:
                    raise ValueError()
                sessions[key] = Session(d['seed'],d['model'])
                sessions.move_to_end(key)
                if len(sessions) > 8:
                    sessions.popitem(last=False)
            if key not in sessions or d['tick'] != sessions[key].world.env.elapsed_steps:
                return self.send_error(409)
            sessions.move_to_end(key)
            data = sessions[key].advance(d['mode'])
        except Exception:
            import traceback
            traceback.print_exc()
            return self.send_error(400)
        self.send_data(json.dumps(data).encode(),'application/json')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--export',type=Path)
    args = p.parse_args()
    if args.export:
        args.export.write_bytes(page())
    else:
        with HTTPServer(('127.0.0.1',0),Viewer) as server:
            server.html = page(True)
            server.url = f'http://127.0.0.1:{server.server_port}'
            print(server.url, flush=True)
            webbrowser.open(server.url)
            server.serve_forever()
