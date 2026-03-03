"""
Launcher: sets working directory and path correctly, then calls main.
Run: python run.py ta01.txt ta31.txt
"""
import sys
import os

proj = os.path.dirname(os.path.abspath(__file__))
os.chdir(proj)
sys.path.insert(0, proj)
sys.argv = [os.path.join(proj, "main.py")] + sys.argv[1:]

exec(open(os.path.join(proj, "main.py")).read())
