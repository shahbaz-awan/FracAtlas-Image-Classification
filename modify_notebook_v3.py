import json, os

src = 'CV_LABTASK_14_fixed_v2.ipynb'
new = 'CV_LABTASK_14_fixed_v3.ipynb'

with open(src, 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell['cell_type'] == 'code' and any('shutil.rmtree' in line for line in cell.get('source', [])):
        # Replace the loop that deletes directories with a safer version
        new_source = []
        for line in cell['source']:
            if 'shutil.rmtree' in line:
                # comment out removal
                new_source.append('# ' + line)
            elif 'os.makedirs(d)' in line:
                # keep creation but ensure exist_ok=True
                new_source.append(line.replace('os.makedirs(d)', "os.makedirs(d, exist_ok=True)"))
            elif "os.makedirs(os.path.join(d, 'Not Fractured'))" in line:
                new_source.append(line.replace("'Not Fractured'", "'Non_fractured'"))
            else:
                new_source.append(line)
        cell['source'] = new_source
    # Also replace any remaining 'Not Fractured' strings
    if cell['cell_type'] == 'code':
        cell['source'] = [line.replace("'Not Fractured'", "'Non_fractured'") for line in cell['source']]
        cell['source'] = [line.replace('Not Fractured', 'Non_fractured') for line in cell['source']]

with open(new, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)
print('Created', new)
