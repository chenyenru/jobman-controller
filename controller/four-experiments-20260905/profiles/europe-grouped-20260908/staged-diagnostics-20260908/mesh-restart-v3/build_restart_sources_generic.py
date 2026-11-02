"""Build a new request's local source manifest using the frozen reviewed builder.

Default reproduces the existing step-24 bundle byte-for-byte. No remote action.
"""
import argparse
import hashlib
from pathlib import Path
import re

ORIGINAL=Path('/tmp/geo3k_build_restart_sources_20260908.py')
ORIGINAL_SHA='60141b965b42c0111f832521d00918007b877b2107b731b989030b57ac847337'
DEFAULT_REQUEST='75ad99660ab8243539747663cc1816e1'


def source_for(request_id):
    if not isinstance(request_id,str) or re.fullmatch('[0-9a-f]{32}',request_id) is None:
        raise ValueError('Request ID must be exactly 32 lowercase hexadecimal characters')
    raw=ORIGINAL.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=ORIGINAL_SHA:
        raise RuntimeError('Frozen original source builder changed')
    source=raw.decode();anchor='REQUEST='+repr(DEFAULT_REQUEST)
    if source.count(anchor)!=1:raise RuntimeError('Frozen request assignment differs')
    return source.replace(anchor,'REQUEST='+repr(request_id),1)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request-id',default=DEFAULT_REQUEST)
    args=parser.parse_args(argv)
    source=source_for(args.request_id)
    # Preserve every source/version pin, shared module destination, original
    # immutable publication check, and entry renderer in the reviewed builder.
    namespace={'__name__':'__main__','__file__':str(ORIGINAL)}
    exec(compile(source,str(ORIGINAL),'exec'),namespace)


if __name__=='__main__':main()
