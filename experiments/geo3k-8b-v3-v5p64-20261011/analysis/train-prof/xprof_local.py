import sys
from xprof import server
server._get_wildcard_address = lambda port: "127.0.0.1"  # localhost only; reach it through an SSH tunnel
sys.exit(server.main())
