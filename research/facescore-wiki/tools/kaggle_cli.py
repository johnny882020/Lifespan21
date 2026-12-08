"""Run the Kaggle CLI against www.kaggle.com/api (where the session proxy injects the API token)."""
import os, sys
os.environ.setdefault("KAGGLE_API_TOKEN", "proxy-injected")
import kagglesdk.kaggle_env as ke
ke._env_to_endpoint[ke.KaggleEnv.PROD] = "https://www.kaggle.com/api"
# set KAGGLE_USERNAME to your Kaggle user name
from kaggle.api.kaggle_api_extended import KaggleApi
# the token travels in the request body for introspection, where the proxy cannot add it
KaggleApi._introspect_token = lambda self, tok: os.environ["KAGGLE_USERNAME"]
from kaggle.cli import main
sys.exit(main())
