import os
import pandas as pd
import torch
import sqlalchemy
from .config import ModelConfig
from .factors import FeatureEngineer

class CryptoDataLoader:
    def __init__(self):
        self.engine = sqlalchemy.create_engine(ModelConfig.DB_URL)
        self.feat_tensor = None
        self.raw_data_cache = None
        self.target_ret = None
        self.addresses = []
        
    def load_data(self, limit_tokens=500):
        """Load the training set.

        Two sources are supported:

        * ``ALPHAGPT_DATA_DIR`` (a local dataset directory) -- used when the
          environment variable is set.  The layout is the one this project
          uses: ``<root>/<SYMBOL>/1h.parquet``, one row per closed 60-minute
          bar, indexed by the UTC bar close.
        * otherwise the upstream PostgreSQL schema (``tokens`` / ``ohlcv``).

        The local path is what the yukaCTA crypto project needs: there is no
        PostgreSQL instance here, and the meme-token schema does not describe
        our instruments.
        """
        data_dir = os.environ.get("ALPHAGPT_DATA_DIR")
        if data_dir:
            return self.load_local(data_dir)

        print("Loading data from SQL...")
        top_query = f"""
        SELECT address FROM tokens 
        LIMIT {limit_tokens} 
        """
        self.addresses = pd.read_sql(top_query, self.engine)['address'].tolist()
        if not self.addresses: raise ValueError("No tokens found.")
        addr_str = "'" + "','".join(self.addresses) + "'"
        data_query = f"""
        SELECT time, address, open, high, low, close, volume, liquidity, fdv
        FROM ohlcv
        WHERE address IN ({addr_str})
        ORDER BY time ASC
        """
        df = pd.read_sql(data_query, self.engine)
        def to_tensor(col):
            pivot = df.pivot(index='time', columns='address', values=col)
            pivot = pivot.reindex(columns=self.addresses)
            pivot = pivot.fillna(method='ffill').fillna(0.0)
            return torch.tensor(pivot.values.T, dtype=torch.float32, device=ModelConfig.DEVICE)
        self.raw_data_cache = {
            'open': to_tensor('open'),
            'high': to_tensor('high'),
            'low': to_tensor('low'),
            'close': to_tensor('close'),
            'volume': to_tensor('volume'),
            'liquidity': to_tensor('liquidity'),
            'fdv': to_tensor('fdv')
        }
        self.feat_tensor = FeatureEngineer.compute_features(self.raw_data_cache)
        op = self.raw_data_cache['open']
        t1 = torch.roll(op, -1, dims=1)
        t2 = torch.roll(op, -2, dims=1)
        self.target_ret = torch.log(t2 / (t1 + 1e-9))
        self.target_ret[:, -2:] = 0.0
        print(f"Data Ready. Shape: {self.feat_tensor.shape}")

    def load_local(self, data_dir, symbol=None):
        """Load a local parquet dataset instead of the PostgreSQL schema.

        ``data_dir`` is a directory that contains ``<SYMBOL>/1h.parquet``
        (the layout produced by ``tools/fetch_crypto.py``).  ``symbol`` picks
        one file; without it the alphabetically first symbol is used.

        The upstream feature builder needs ``liquidity`` and ``fdv`` columns
        that crypto bars do not have.  They are filled with the quote volume
        as a stand-in, which keeps the tensor shapes consistent.
        """
        import pathlib

        root = pathlib.Path(data_dir)
        if symbol is None:
            candidates = sorted(p for p in root.glob("*/1h.parquet"))
            if not candidates:
                raise FileNotFoundError(f"no <SYMBOL>/1h.parquet under {root}")
            path = candidates[0]
        else:
            path = root / symbol / "1h.parquet"
            if not path.exists():
                raise FileNotFoundError(f"no dataset at {path}")

        df = pd.read_parquet(path)
        idx = pd.DatetimeIndex(df.index)
        df.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
        df = df.sort_index()
        # drop the still-forming bar (close time in the future)
        df = df[df.index <= pd.Timestamp.now(tz="UTC")]
        self.addresses = [path.parent.name]

        def to_tensor(col):
            series = df[col].to_numpy(dtype="float32")
            return torch.tensor(series[None, :], dtype=torch.float32, device=ModelConfig.DEVICE)

        volume = to_tensor('volume')
        self.raw_data_cache = {
            'open': to_tensor('open'),
            'high': to_tensor('high'),
            'low': to_tensor('low'),
            'close': to_tensor('close'),
            'volume': volume,
            # stand-ins for the meme-token columns: the upstream feature
            # builder needs them, but their *values* are meaningless for a
            # liquid crypto instrument.
            'liquidity': volume,
            'fdv': to_tensor('close'),
        }
        self.feat_tensor = FeatureEngineer.compute_features(self.raw_data_cache)
        op = self.raw_data_cache['open']
        t1 = torch.roll(op, -1, dims=1)
        t2 = torch.roll(op, -2, dims=1)
        self.target_ret = torch.log(t2 / (t1 + 1e-9))
        self.target_ret[:, -2:] = 0.0
        print(f"Data Ready (local: {path}). Shape: {self.feat_tensor.shape}")
        return self.feat_tensor
