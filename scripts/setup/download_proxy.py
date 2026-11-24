"""Temporary localhost CONNECT proxy for downloading HTTPS installation packages.

Run on a machine with internet access and forward its printed port over SSH.
Stop with Ctrl-C after installation. This is not a general-purpose web proxy.
"""
import http.server
import os
import select
import socket


class Proxy(http.server.BaseHTTPRequestHandler):
    def do_CONNECT(self):
        hostname, port = self.path.rsplit(":", 1)
        try:
            upstream = socket.create_connection((hostname, int(port)), timeout=30)
        except OSError:
            self.send_error(502)
            return
        with upstream:
            self.send_response(200, "Connection established")
            self.end_headers()
            sockets = [self.connection, upstream]
            while ready := select.select(sockets, [], [], 90)[0]:
                for source in ready:
                    data = source.recv(262144)
                    if not data:
                        return
                    (upstream if source is self.connection else self.connection).sendall(data)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    print(f"PID={os.getpid()} PORT={server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
