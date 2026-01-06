import json

src = 'CV_LABTASK_14_fixed_v4.ipynb'
new = 'CV_LABTASK_14_fixed_v5.ipynb'

with open(src, 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell['cell_type'] == 'code' and any('# move_files' in line for line in cell.get('source', [])):
        new_source = []
        for line in cell['source']:
            if line.lstrip().startswith('# move_files'):
                # Remove leading comment and any extra whitespace
                uncommented = line.lstrip()[2:]  # strip '# '
                new_source.append(uncommented)
            else:
                new_source.append(line)
        cell['source'] = new_source

with open(new, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)
print('Created', new)
