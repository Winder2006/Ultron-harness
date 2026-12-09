"""Runs INSIDE the network runner's sandbox (stdlib only, no harness imports).

The sandbox has its own empty network namespace: no interfaces but loopback, no DNS, no route anywhere. This
forwarder listens on the sandbox's 127.0.0.1:<port> and relays each connection to a Unix socket bound in from the
harness, where the egress proxy checks every destination against the scope and the address guard. Tools inside
reach the network only by using HTTP(S)_PROXY=127.0.0.1:<port>; anything that ignores the proxy has no way out.

Usage: python3 runner_forward.py <unix socket path> <port> <ready file>
"""
import select
import socket
import sys
import threading


def pipe(a, b):
    try:
        socks = [a, b]
        while True:
            ready, _, _ = select.select(socks, [], [], 600)
            if not ready:
                return
            for s in ready:
                data = s.recv(65536)
                if not data:
                    return
                (b if s is a else a).sendall(data)
    except OSError:
        pass
    finally:
        for s in (a, b):
            try:
                s.close()
            except OSError:
                pass


def main():
    path, port, ready = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind(("127.0.0.1", port))
    ls.listen(64)
    with open(ready, "w") as f:
        f.write("ok")
    while True:
        client, _ = ls.accept()
        try:
            up = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            up.connect(path)
        except OSError:
            client.close()
            continue
        threading.Thread(target=pipe, args=(client, up), daemon=True).start()


if __name__ == "__main__":
    main()
