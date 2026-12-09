#!/usr/bin/env python3
"""Explicit single-frame TXT/TXT.GZ -> canonical training CSR NPZ conversion."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from spor.histograms import convert_txt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--zip-member',help='Original TXT member path inside --input scene ZIP')
    p.add_argument('--height',type=int,default=192)
    p.add_argument('--width',type=int,default=256)
    p.add_argument('--bins',type=int,default=672)
    a=p.parse_args()
    print(json.dumps(convert_txt(a.input,a.output,a.height,a.width,a.bins,zip_member=a.zip_member),indent=2))


if __name__=='__main__':main()
