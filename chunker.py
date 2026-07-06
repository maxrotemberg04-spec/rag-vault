from pathlib import Path
files = list(Path("/Users/maxrotemberg/Documents/FOCUS").rglob("*.md"))
print(len(files), "notes found")
