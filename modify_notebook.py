import json, os

nb_path = 'CV_LABTASK_14_fixed.ipynb'
new_path = 'CV_LABTASK_14_fixed_v2.ipynb'

with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Update directory creation cell (cell index 1)
# Find the cell containing "os.makedirs(os.path.join(d, 'Not Fractured'))"
for cell in nb['cells']:
    if cell['cell_type'] == 'code' and any("Not Fractured" in line for line in cell.get('source', [])):
        new_source = []
        for line in cell['source']:
            new_source.append(line.replace("'Not Fractured'", "'Non_fractured'"))
        cell['source'] = new_source
        break

# Also update any remaining references (e.g., comments) – optional
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        cell['source'] = [line.replace("Not Fractured", "Non_fractured") for line in cell['source']]

with open(new_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)
print('Notebook modified and saved as', new_path)
