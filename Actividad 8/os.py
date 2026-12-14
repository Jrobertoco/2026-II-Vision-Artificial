import os
import platform

print("Procesador:", platform.processor())

print("Procesadores logicos:", os.cpu_count())

import psutil

print(
    "Nucleos fisicos:",
    psutil.cpu_count(logical=False)
)

print(
    "Procesadores logicos:",
    psutil.cpu_count(logical=True)
)