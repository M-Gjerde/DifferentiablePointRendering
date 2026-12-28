"""Small real subprocess exercising the viewer protocol without a renderer/GPU."""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from viewer_session import ViewerSession, TUNABLE_FIELDS, atomic_json, materialize_workspace
from config import parse_args

# Validate the viewer's complete argument list against the real training CLI.
parsed_config=parse_args()

parser = argparse.ArgumentParser()
parser.add_argument('-o', type=Path)
parser.add_argument('--viewer-session', type=Path)
parser.add_argument('--viewer-live-interval', type=float, default=.1)
parser.add_argument('--viewer-workspace', type=Path)
args, other = parser.parse_known_args()
args.o.mkdir(parents=True, exist_ok=True)
config = SimpleNamespace(output_dir=args.o, scene_xml=args.o / 'scene.xml',
                         iterations=10000, resume_iteration_offset=0,
                         **{name: .1 for name in TUNABLE_FIELDS})
config.scene_xml.write_text('<scene/>')
session = ViewerSession(args.viewer_session, .1)
received = dict(arguments=sys.argv,auto_dataset_ground_truth=parsed_config.auto_dataset_ground_truth,
                override_iterations='--iterations' in sys.argv,override_sampling='--adjoint-spp' in sys.argv,
                override_cadence='--save-ply-files-interval' in sys.argv,
                iterations=parsed_config.iterations,samples=parsed_config.renderer_settings.adjoint_spp,
                cadence=parsed_config.save_ply_files_interval)
if args.viewer_workspace:
    bundle = materialize_workspace(args.viewer_workspace, args.viewer_session / 'initial_scene.xml')
    config.scene_xml = args.viewer_session / 'initial_scene.xml'
    received['seed_points'] = bundle['pointcloud']
    received['seed_contents'] = Path(bundle['pointcloud']).read_text()
session.configure(config)
atomic_json(args.viewer_session / 'received.json', received)
for iteration in range(1000):
    session.boundary(config, iteration)
    if session.stop_requested:
        break
    count = 2 + iteration % 3
    values = (np.full((count, 3), [1, 2, 3]), np.tile([1, 0, 0, 0], (count, 1)),
              np.full((count, 2), .1), np.full((count, 3), .5), np.full(count, .9),
              np.full(count, -.1), np.zeros(count))
    session.progress(iteration, {'total_loss_value': 1/(iteration+1)}, count, .01)
    session.publish(iteration, values)
    time.sleep(.01)
session.finish()
