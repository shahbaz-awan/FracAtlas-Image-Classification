import json, os

src = 'CV_LABTASK_14_fixed_v3.ipynb'
new = 'CV_LABTASK_14_fixed_v4.ipynb'

with open(src, 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell['cell_type'] == 'code' and any('for d in [TRAIN_DIR, VALID_DIR, TEST_DIR]:' in line for line in cell.get('source', [])):
        new_source = []
        for line in cell['source']:
            # Remove the if block and comment out shutil.rmtree
            if 'if os.path.exists(d):' in line:
                # replace with a comment indicating we skip deletion
                new_source.append('# Skipping deletion of existing directories\n')
                continue
            if 'shutil.rmtree(d)' in line:
                # comment out removal line
                new_source.append('# ' + line)
                continue
            # Ensure os.makedirs calls have exist_ok=True
            if "os.makedirs(d)" in line:
                new_source.append(line.replace('os.makedirs(d)', "os.makedirs(d, exist_ok=True)"))
                continue
            if "os.makedirs(os.path.join(d, 'Fractured'))" in line:
                new_source.append(line.replace("os.makedirs(os.path.join(d, 'Fractured'))", "os.makedirs(os.path.join(d, 'Fractured'), exist_ok=True)"))
                continue
            if "os.makedirs(os.path.join(d, 'Non_fractured'))" in line:
                new_source.append(line.replace("os.makedirs(os.path.join(d, 'Non_fractured'))", "os.makedirs(os.path.join(d, 'Non_fractured'), exist_ok=True)"))
                continue
            new_source.append(line)
        cell['source'] = new_source
    # Also replace any stray 'Not Fractured' with 'Non_fractured'
    if cell['cell_type'] == 'code':
        cell['source'] = [line.replace("'Not Fractured'", "'Non_fractured'") for line in cell['source']]
        cell['source'] = [line.replace('Not Fractured', 'Non_fractured') for line in cell['source']]

with open(new, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)
print('Created', new)
