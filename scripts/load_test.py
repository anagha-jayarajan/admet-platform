import threading
import time

import requests

URL = "http://localhost:8080/predict"
PAYLOAD = {"smiles": ["CC(=O)OC1=CC=CC=C1C(=O)O"] * 500}
DURATION = 180  # seconds
STOP = time.time() + DURATION
count = 0
lock = threading.Lock()


def worker():
    global count
    while time.time() < STOP:
        try:
            requests.post(URL, json=PAYLOAD, timeout=60)
            with lock:
                count += 1
        except requests.RequestException:
            time.sleep(1)


print(f"Sending load for {DURATION} seconds...")
threads = [threading.Thread(target=worker) for _ in range(24)]
for t in threads:
    t.start()

while time.time() < STOP:
    time.sleep(15)
    print(f"  {count} requests sent so far")

for t in threads:
    t.join()
print(f"Done. Total requests: {count}")