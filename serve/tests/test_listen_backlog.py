"""The HTTP listener: its backlog holds a burst of simultaneous clients, and its address may be an IPv6 one."""
import socket
import subprocess
import sys
import unittest

from serve import ROOT
from serve.handler import Server


class ListenBacklog(unittest.TestCase):
    def test_backlog_is_wide(self):
        self.assertGreaterEqual(Server.request_queue_size, 128)

    def test_a_burst_of_connections_waits_in_the_queue(self):
        # nothing accepts yet: every client must still get through the handshake
        srv = Server(("127.0.0.1", 0), lambda *a: None)
        clients = []
        try:
            port = srv.server_address[1]
            for _ in range(60):
                c = socket.create_connection(("127.0.0.1", port), timeout=2)
                clients.append(c)
            self.assertEqual(len(clients), 60)
        finally:
            for c in clients:
                c.close()
            srv.server_close()

    def test_an_ipv6_address_is_listened_on(self):
        try:
            srv = Server(("::1", 0), lambda *a: None)
        except OSError as e:
            self.skipTest(f"no IPv6 here: {e}")
        try:
            socket.create_connection(("::1", srv.server_address[1]), timeout=2).close()
        finally:
            srv.server_close()

    def test_only_a_taken_port_is_said_to_be_in_use(self):
        def said(host, port):
            return subprocess.run([sys.executable, "-m", "serve.server", "--mock-engine", "--host", host, "--port", str(port)],
                                  cwd=ROOT, capture_output=True, text=True, timeout=60).stderr
        with socket.create_server(("127.0.0.1", 0)) as taken:
            self.assertIn("is in use", said("127.0.0.1", taken.getsockname()[1]))
        refused = said("203.0.113.1", 8080)                # an address of no interface here
        self.assertIn("cannot listen on 203.0.113.1", refused)
        self.assertNotIn("in use", refused)


if __name__ == "__main__":
    unittest.main()
