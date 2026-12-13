"""Qt UI smoke test for bodylab.py."""
import sys
from pathlib import Path
from PyQt5.QtWidgets import QApplication
from bodylab import BodyWindow, BodyReview
from engine.body_project import BodyProject, BODY_PROJECTS
from tools.client import WORK

app = QApplication(sys.argv)
projects = sorted(BODY_PROJECTS.iterdir(), key=lambda p: p.stat().st_mtime)
assert projects, 'No body project found'
p = BodyProject(projects[-1])
win = BodyWindow()
win.attach(p)
win.show()
app.processEvents()
win.grab().save(str(WORK / 'body_ui_test.png'))

if p.data['exports']:
    rev = BodyReview(win, p)
    rev.show()
    app.processEvents()
    rev.grab().save(str(WORK / 'body_review_test.png'))
    rev.close()

win.close()
print('UI SMOKE TEST PASSED:', projects[-1].name)
