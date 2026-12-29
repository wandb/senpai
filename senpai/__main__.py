"""Start one controller: `python -m senpai --config_path launch.yaml --role advisor`."""

import simple_parsing as sp
from dotenv import load_dotenv

from senpai.config import Config
from senpai.controller import run

load_dotenv()
run(sp.parse(Config, add_config_path_arg=True))
