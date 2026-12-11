"""Retrieve or verify the two pinned public reference tables used in external QC."""
from pathlib import Path
from urllib.request import urlopen
from hashlib import sha256
from tempfile import NamedTemporaryFile
import argparse

HERE = Path(__file__).resolve().parents[1]/"data"/"external"/"chembl"
ORIGIN = ("https://raw.githubusercontent.com/OpenADMET/data-catalogs/"
          "c95aff3aa35e0adfb2f684889b495d39948fdf71/catalogs/activities/"
          "ChEMBL_Microsomal/ChEMBL35_Microsome/unscaled/")
FILES = {
    "ChEMBL_HLM_CL_unscaled_aggregated.parquet":"e2e506415a8b639b3b6373d29aa32a77a3e88d45179775a352c375ff80396af0",
    "ChEMBL_MLM_CL_unscaled_raw.parquet":"48a24abaf058c09c52d1e61b04a191fb90e8297a44b0480574a02eee5e4676c0",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline",action="store_true")
    args=parser.parse_args()
    HERE.mkdir(parents=True,exist_ok=True)
    for name,digest in FILES.items():
        path=HERE/name
        if path.is_file():
            if sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError(f"Unexpected existing file: {path}")
        else:
            if args.offline: raise FileNotFoundError(path)
            with urlopen(ORIGIN+name,timeout=75) as response: data=response.read()
            if sha256(data).hexdigest()!=digest: raise ValueError(f"Source digest mismatch: {name}")
            with NamedTemporaryFile(dir=HERE,delete=False) as stream:
                stream.write(data)
                temporary=Path(stream.name)
            temporary.replace(path)
        print("Verified",name)


if __name__=="__main__":
    main()

