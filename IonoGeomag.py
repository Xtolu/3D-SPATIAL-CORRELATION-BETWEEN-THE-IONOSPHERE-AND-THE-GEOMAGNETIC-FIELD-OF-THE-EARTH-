Flask==2.2.5
pandas==2.2.2
numpy==1.26.4
scipy==1.11.1
matplotlib==3.8.0
python-dateutil==2.8.2
openpyxl==3.1.2
xlrd==2.0.1

from flask import Flask, request, jsonify, send_file
from werkzeug.utils import secure_filename
import os
from analysis import load_and_merge_files, compute_correlations_and_plots
from datetime import datetime

UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULTS_FOLDER'] = RESULTS_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  # 200MB

@app.route('/')
def hello():
    return "Geomag–Ionosphere analysis backend. Use /analyze endpoint."

@app.route('/analyze', methods=['POST'])
def analyze():
    """
    Expects multipart/form-data:
      - geomag_files: one or more files (SuperMAG CSV/Excel)
      - iono_files: one or more files (DIDBase ionogram CSV/Excel)
      - params: JSON string or form fields, optional:
            station: default 'Ilorin'
            start_date: 'YYYY-MM-DD'
            end_date: 'YYYY-MM-DD'
            time_tolerance_minutes: int (how close timestamps must be to align)
            resample: '1H' or '1D' etc.
            variables_geomag: comma-separated names to pick (e.g. 'Bx,By,Bz,|B|')
            variables_iono: comma-separated (e.g. 'foF2,hmF2')
    """
    # Save uploaded files
    geomag_files = request.files.getlist('geomag_files')
    iono_files = request.files.getlist('iono_files')
    if not geomag_files and not iono_files:
        return jsonify({"error":"Upload geomag_files and/or iono_files"}), 400

    saved_geomag = []
    saved_iono = []
    for f in geomag_files:
        fname = secure_filename(f.filename)
        path = os.path.join(app.config['UPLOAD_FOLDER'], f"geomag_{datetime.utcnow().timestamp()}_{fname}")
        f.save(path)
        saved_geomag.append(path)
    for f in iono_files:
        fname = secure_filename(f.filename)
        path = os.path.join(app.config['UPLOAD_FOLDER'], f"iono_{datetime.utcnow().timestamp()}_{fname}")
        f.save(path)
        saved_iono.append(path)

    # Parameters (simple form parsing)
    params = {}
    for key in ['station','start_date','end_date','time_tolerance_minutes','resample',
                'variables_geomag','variables_iono']:
        val = request.form.get(key)
        if val:
            params[key] = val

    # Load and merge
    try:
        geomag_df = load_and_merge_files(saved_geomag, filetype_hint='geomag')
        iono_df   = load_and_merge_files(saved_iono, filetype_hint='iono')
    except Exception as e:
        return jsonify({"error": f"Failed loading files: {str(e)}"}), 500

    # Compute correlations and produce plots
    try:
        result_csv, plots = compute_correlations_and_plots(
            geomag_df, iono_df, results_folder=app.config['RESULTS_FOLDER'], params=params
        )
    except Exception as e:
        return jsonify({"error": f"Analysis error: {str(e)}"}), 500

    # Return response with result CSV path and plots list
    response = {
        "result_csv": result_csv,
        "plots": plots
    }
    return jsonify(response), 200

@app.route('/download/<path:fname>', methods=['GET'])
def download(fname):
    path = os.path.join(app.config['RESULTS_FOLDER'], fname)
    if os.path.exists(path):
        return send_file(path, as_attachment=True)
    else:
        return jsonify({"error":"File not found"}), 404

if __name__ == '__main__':
    app.run(debug=True, port=5000)
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import os
import matplotlib.pyplot as plt
from dateutil import parser
from typing import List, Tuple, Dict

# Helper: try to detect datetime column
DATETIME_CANDIDATES = ['datetime','time','timestamp','date','Date','DATE','Time']

def read_any_table(path: str) -> pd.DataFrame:
    """Try reading CSV or Excel and return a DataFrame."""
    if path.lower().endswith('.csv'):
        return pd.read_csv(path)
    else:
        # try excel
        return pd.read_excel(path, sheet_name=None)  # may return dict of sheets

def normalize_to_df(obj):
    """If excel returned dict, concat sheets; else return df."""
    if isinstance(obj, dict):
        dfs = []
        for k,v in obj.items():
            if isinstance(v, pd.DataFrame):
                v['__sheet__'] = k
                dfs.append(v)
        return pd.concat(dfs, ignore_index=True)
    elif isinstance(obj, pd.DataFrame):
        return obj
    else:
        raise ValueError("Unknown file content")

def detect_datetime_col(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    for c in cols:
        if any(x.lower() in str(c).lower() for x in DATETIME_CANDIDATES):
            return c
    # try to parse first column values as datetime
    for c in cols[:3]:
        try:
            pd.to_datetime(df[c].dropna().iloc[:10])
            return c
        except Exception:
            pass
    raise ValueError("No datetime column detected. Please rename your datetime column to 'datetime' or similar.")

def load_and_merge_files(paths: List[str], filetype_hint: str='geomag') -> pd.DataFrame:
    frames = []
    for p in paths:
        raw = read_any_table(p)
        df = normalize_to_df(raw)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    big = pd.concat(frames, ignore_index=True)
    # try to find datetime column
    dt_col = None
    try:
        dt_col = detect_datetime_col(big)
    except ValueError:
        # Some data may have separate date/time columns: attempt combine
        if 'Date' in big.columns and 'Time' in big.columns:
            big['datetime'] = pd.to_datetime(big['Date'].astype(str) + ' ' + big['Time'].astype(str))
            dt_col = 'datetime'
    if dt_col is None:
        raise ValueError("Couldn't find or create datetime column in dataset.")
    big['datetime'] = pd.to_datetime(big[dt_col], errors='coerce')
    big = big.dropna(subset=['datetime'])
    big = big.sort_values('datetime').reset_index(drop=True)
    return big

def align_by_time(g_df: pd.DataFrame, i_df: pd.DataFrame, tolerance_minutes:int=30, resample: str=None) -> pd.DataFrame:
    # Resample both to common time grid if requested
    g = g_df.copy().set_index('datetime')
    i = i_df.copy().set_index('datetime')
    if resample:
        g = g.resample(resample).mean().interpolate()
        i = i.resample(resample).mean().interpolate()
        merged = pd.concat([g, i], axis=1, join='inner')
        merged = merged.dropna(how='all')
        return merged.reset_index()
    else:
        # nearest-merge by index using tolerance
        merged = pd.merge_asof(g.sort_index(), i.sort_index(), left_index=True, right_index=True,
                               direction='nearest', tolerance=pd.Timedelta(minutes=tolerance_minutes))
        merged = merged.dropna(how='all').reset_index()
        return merged

def compute_correlations_and_plots(g_df: pd.DataFrame, i_df: pd.DataFrame,
                                   results_folder: str, params: Dict = None) -> Tuple[str, List[str]]:
    params = params or {}
    tolerance = int(params.get('time_tolerance_minutes', 30))
    resample = params.get('resample', None)
    # variables
    geomag_vars = params.get('variables_geomag')
    iono_vars = params.get('variables_iono')

    # Heuristics for variable names if not provided:
    def pick_cols(df, candidates):
        cols = list(df.columns)
        picks = []
        for pat in candidates:
            for c in cols:
                if pat.lower() in str(c).lower():
                    picks.append(c)
                    break
        return picks

    if not geomag_vars:
        geomag_vars = ','.join(pick_cols(g_df, ['bx','by','bz','x','y','z','b_total','bt','|b|','b']))
    if not iono_vars:
        iono_vars = ','.join(pick_cols(i_df, ['fof2','hmf2','foF2','hmF2','f0f2','hmf2','critical frequency','hm']))

    geomag_vars = [v.strip() for v in geomag_vars.split(',') if v.strip()]
    iono_vars   = [v.strip() for v in iono_vars.split(',') if v.strip()]

    merged = align_by_time(g_df, i_df, tolerance_minutes=tolerance, resample=resample)
    if merged.empty:
        raise ValueError("No overlapping timestamps after alignment. Try increasing tolerance or resampling.")

    results = []
    plots = []
    for gv in geomag_vars:
        if gv not in merged.columns: continue
        for iv in iono_vars:
            if iv not in merged.columns: continue
            x = merged[gv].astype(float)
            y = merged[iv].astype(float)
            mask = x.notna() & y.notna()
            if mask.sum() < 3:
                r, p = np.nan, np.nan
            else:
                r, p = pearsonr(x[mask], y[mask])
            results.append({
                'geomag_var': gv,
                'iono_var': iv,
                'r': float(r) if not np.isnan(r) else None,
                'p_value': float(p) if not np.isnan(p) else None,
                'n': int(mask.sum())
            })

            # produce a plot
            fig, ax = plt.subplots(figsize=(7,4))
            ax.plot(merged.loc[mask,'datetime'], x[mask], label=gv)
            ax.plot(merged.loc[mask,'datetime'], y[mask], label=iv)
            ax.set_title(f"{gv} vs {iv} (r={r:.3f} n={mask.sum()})" if r is not None else f"{gv} vs {iv}")
            ax.legend()
            fname = f"{gv}__{iv}__plot.png".replace(' ','_').replace('/','_')
            fpath = os.path.join(results_folder, fname)
            fig.tight_layout()
            fig.savefig(fpath)
            plt.close(fig)
            plots.append(fname)

    # Save results CSV
    res_df = pd.DataFrame(results)
    csv_name = f"correlations_{pd.Timestamp.utcnow().strftime('%Y%m%d_%H%M%S')}.csv"
    csv_path = os.path.join(results_folder, csv_name)
    res_df.to_csv(csv_path, index=False)

    return csv_name, plots
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Geomag–Ionosphere Correlation</title>
  <link rel="stylesheet" href="styles.css" />
</head>
<body>
  <main>
    <h1>Geomagnetic ⇄ Ionosphere Correlation</h1>

    <section class="upload">
      <h2>Upload files</h2>
      <form id="uploadForm">
        <label>Geomag files (SuperMAG CSV/Excel)</label>
        <input type="file" id="geomag_files" name="geomag_files" multiple />
        <label>Ionosonde files (DIDBase CSV/Excel)</label>
        <input type="file" id="iono_files" name="iono_files" multiple />
        <label>Optional: Variables (geomag comma-separated)</label>
        <input type="text" id="variables_geomag" placeholder="e.g. Bx,By,Bz,|B|" />
        <label>Optional: Variables (iono comma-separated)</label>
        <input type="text" id="variables_iono" placeholder="e.g. foF2,hmF2" />
        <label>Time tolerance minutes (default 30)</label>
        <input type="number" id="time_tolerance_minutes" value="30" />
        <button type="submit">Analyze</button>
      </form>
    </section>

    <section id="results" style="display:none">
      <h2>Results</h2>
      <div id="summary"></div>
      <div id="plots"></div>
      <div id="download"></div>
    </section>
  </main>
  <script src="main.js"></script>
</body>
</html>
const form = document.getElementById('uploadForm');
const resultsDiv = document.getElementById('results');
const summaryDiv = document.getElementById('summary');
const plotsDiv = document.getElementById('plots');
const downloadDiv = document.getElementById('download');

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  summaryDiv.innerHTML = 'Processing...';
  plotsDiv.innerHTML = '';
  downloadDiv.innerHTML = '';
  resultsDiv.style.display = 'block';

  const fd = new FormData();
  const geomagInput = document.getElementById('geomag_files');
  const ionoInput = document.getElementById('iono_files');

  for (const f of geomagInput.files) fd.append('geomag_files', f);
  for (const f of ionoInput.files) fd.append('iono_files', f);

  const vg = document.getElementById('variables_geomag').value;
  const vi = document.getElementById('variables_iono').value;
  const tol = document.getElementById('time_tolerance_minutes').value;

  if (vg) fd.append('variables_geomag', vg);
  if (vi) fd.append('variables_iono', vi);
  if (tol) fd.append('time_tolerance_minutes', tol);

  try {
    const resp = await fetch('http://localhost:5000/analyze', {
      method: 'POST',
      body: fd
    });
    const data = await resp.json();
    if (!resp.ok) {
      summaryDiv.innerHTML = `<pre style="color:red">${JSON.stringify(data,null,2)}</pre>`;
      return;
    }
    summaryDiv.innerHTML = `<p>Result CSV: <a href="http://localhost:5000/download/${data.result_csv}" target="_blank">${data.result_csv}</a></p>`;

    // show plots
    if (data.plots && data.plots.length) {
      for (const p of data.plots) {
        const img = document.createElement('img');
        img.src = `http://localhost:5000/download/${p}`;
        plotsDiv.appendChild(img);
      }
    } else {
      plotsDiv.innerHTML = '<p>No plots generated.</p>';
    }
  } catch (err) {
    summaryDiv.innerHTML = `<pre style="color:red">${err}</pre>`;
  }
});

