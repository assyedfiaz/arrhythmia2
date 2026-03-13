import os
import urllib.request

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
HADOOP_BIN = os.path.join(PROJECT_ROOT, "hadoop", "bin")
WINUTILS_URL = "https://github.com/cdarlint/winutils/raw/master/hadoop-3.2.0/bin/winutils.exe"
WINUTILS_PATH = os.path.join(HADOOP_BIN, "winutils.exe")

def setup_hadoop():
    if not os.path.exists(HADOOP_BIN):
        os.makedirs(HADOOP_BIN)
        print(f"Created {HADOOP_BIN}")

    if not os.path.exists(WINUTILS_PATH):
        print(f"Downloading winutils.exe from {WINUTILS_URL}...")
        try:
            urllib.request.urlretrieve(WINUTILS_URL, WINUTILS_PATH)
            print("Download complete.")
        except Exception as e:
            print(f"Failed to download winutils: {e}")
            return
    else:
        print("winutils.exe already exists.")

    print(f"Set HADOOP_HOME to {os.path.dirname(HADOOP_BIN)}")

if __name__ == "__main__":
    setup_hadoop()
