"""Install the released native simulator, numerical policy weights and verification metadata."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import json
from wake_fetch import CONFIG, install_asset


if __name__=="__main__":
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(partial(install_asset,root=Path("data/hydro_public")),
                      json.loads((CONFIG/"hydro_assets.json").read_text())))
