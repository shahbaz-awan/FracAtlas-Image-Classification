import json, os

notebook_path = os.path.abspath('d:/LAB_TASK14/CV_LABTASK_14_fixed_v5.ipynb')

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Find the first code cell (should be the imports cell)
for cell in nb.get('cells', []):
    if cell.get('cell_type') == 'code':
        # Insert Pillow import and setting after existing imports
        source = cell.get('source', [])
        # Ensure lines end with newline
        new_lines = []
        inserted = False
        for line in source:
            new_lines.append(line)
            if not inserted and line.strip().startswith('import'):
                # after the last import line, add Pillow lines
                continue
        # Append Pillow lines at the end of imports block
        pillow_lines = [
            'from PIL import ImageFile\n',
            'ImageFile.LOAD_TRUNCATED_IMAGES = True\n'
        ]
        # Find position after last import line
        insert_idx = 0
        for i, line in enumerate(new_lines):
            if line.strip().startswith('import') or line.strip().startswith('from'):
                insert_idx = i + 1
        new_source = new_lines[:insert_idx] + pillow_lines + new_lines[insert_idx:]
        cell['source'] = new_source
        break

# Write back the notebook
with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print('Notebook updated with Pillow truncated image handling.')
