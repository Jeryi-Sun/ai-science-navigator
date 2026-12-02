from __future__ import annotations
import argparse, json
from release_common import configuration, preflight, safe_main

def main():
    p=argparse.ArgumentParser(description='Validate private API configuration; optionally make minimal real calls.')
    p.add_argument('--env-file',default='.env');p.add_argument('--online',action='store_true')
    a=p.parse_args();s=configuration(a.env_file)
    print(json.dumps(preflight(s) if a.online else {'configuration':'valid','network_checked':False},indent=2))

if __name__=='__main__':safe_main(main)
