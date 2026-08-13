"""Generate the two reproducible Jupyter experiment notebooks.

Run from the repository root.  The notebooks deliberately execute the real
training only when CUDA is available; they never replace unavailable GPU
results with a misleading CPU-scale run.
"""

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def markdown(source: str):
    return nbf.v4.new_markdown_cell(source)


def code(source: str):
    return nbf.v4.new_code_cell(source)


def write(name: str, cells: list):
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    notebook.metadata.language_info = {"name": "python", "version": "3"}
    nbf.write(notebook, NOTEBOOKS / name)


def make_baseline_notebook():
    write(
        "01_baseline_reliability_and_latent_diagnostics.ipynb",
        [
            markdown(
                "# مرحلهٔ ۱ — baseline قابل‌اعتماد و latent diagnostics\n\n"
                "این نوت‌بوک preprocessing داده را بررسی می‌کند، checkpointهای baseline موجود را با همان "
                "dequantization قدیمی ارزیابی می‌کند، و چهار diagnostic sampling را روی MNIST اجرا می‌کند. "
                "checkpointهای موجود پیش از اصلاح `preprocess()` آموزش دیده‌اند؛ پس برای مقایسهٔ منصفانه، "
                "در ارزیابی آن‌ها مسیر legacy نگه داشته شده است. آموزش‌های جدید از فرمول صحیح "
                "$2(I+u)/256-1$ و correction برابر $\\log(128)$ استفاده می‌کنند."
            ),
            code(
                "from pathlib import Path\n"
                "import sys\n"
                "ROOT = Path.cwd().resolve()\n"
                "if not (ROOT / 'jet_pytorch').exists():\n"
                "    ROOT = ROOT.parent\n"
                "assert (ROOT / 'jet_pytorch').exists(), 'Run this notebook from the repository root or notebooks/.'\n"
                "sys.path.insert(0, str(ROOT))\n\n"
                "import json\n"
                "import math\n"
                "import pandas as pd\n"
                "import torch\n"
                "from IPython.display import Image, display\n"
                "from torch.distributions import Normal\n\n"
                "from jet_pytorch import Jet\n"
                "from jet_pytorch.data import MNISTDataset, MNISTMDataset\n"
                "from jet_pytorch.sampling import save_grid\n\n"
                "DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
                "print('repository:', ROOT)\n"
                "print('torch:', torch.__version__, '| device:', DEVICE)"
            ),
            markdown("## ۱. تأیید نوع و بازهٔ داده\n\nاگر این سلول `float32` و بازهٔ `[0, 1]` نشان دهد، تقسیم دوباره بر ۲۵۵ خطا است. اینجا دادهٔ raw واقعاً `uint8` است."),
            code(
                "for dataset_type, label in ((MNISTDataset, 'MNIST'), (MNISTMDataset, 'MNIST-M')):\n"
                "    dataset = dataset_type(ROOT / 'datasets', 'train')\n"
                "    image = dataset[0]\n"
                "    print(f'{label:7s} | length={len(dataset):5d} | shape={tuple(image.shape)} | dtype={image.dtype} | range=[{image.min().item()}, {image.max().item()}]')\n"
                "    assert image.dtype == torch.uint8 and 0 <= image.min() and image.max() <= 255\n"
                "print('Result: _normalise_images(...).div(255) is correct for these loaders.')"
            ),
            markdown("## ۲. خلاصهٔ Gaussianity و اجزای likelihood\n\nبرای checkpointهای قدیمی، `legacy_preprocess` و correction قدیمی `log(127.5)` را استفاده می‌کنیم؛ در غیر این صورت BPD آن‌ها با training history قابل مقایسه نبود. مقدار `E[z²]` باید به ۱، `std_avg` به ۱، و `mean_abs` به صفر نزدیک شود."),
            code(
                "def legacy_preprocess(raw, generator):\n"
                "    x = raw.float().div(255.0)\n"
                "    x = x.mul(2.0).sub(1.0) + torch.rand(x.shape, generator=generator, device=x.device).mul(1.0 / 127.5)\n"
                "    return x.permute(0, 2, 3, 1)\n\n"
                "def moment_summary(values):\n"
                "    values = values.float().reshape(values.shape[0], -1)\n"
                "    mean = values.mean(0)\n"
                "    centered = values - mean\n"
                "    variance = centered.square().mean(0).clamp_min(1e-12)\n"
                "    std = variance.sqrt()\n"
                "    skew = (centered.pow(3).mean(0) / std.pow(3)).mean()\n"
                "    excess = (centered.pow(4).mean(0) / variance.square() - 3).mean()\n"
                "    return {'mean_abs': mean.abs().mean().item(), 'std_avg': std.mean().item(), 'E[z²]': values.square().mean().item(),\n"
                "            'skew_avg': skew.item(), 'excess_kurtosis_avg': excess.item(),\n"
                "            'gaussianity_score': (mean.abs().mean() + (std - 1).abs().mean() + (values.square().mean() - 1).abs()).item()}\n\n"
                "def evaluate_legacy(checkpoint_path, dataset_type, count=2048, batch_size=128, seed=2026):\n"
                "    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)\n"
                "    model = Jet(**checkpoint['model_config']).to(DEVICE)\n"
                "    model.load_state_dict(checkpoint['model'])\n"
                "    model.eval()\n"
                "    dataset = dataset_type(ROOT / 'datasets', 'test')\n"
                "    generator = torch.Generator(device=DEVICE).manual_seed(seed)\n"
                "    latents, logdets = [], []\n"
                "    for start in range(0, min(count, len(dataset)), batch_size):\n"
                "        raw = dataset.images[start:start + batch_size].to(DEVICE)\n"
                "        with torch.no_grad():\n"
                "            latent, logdet = model(legacy_preprocess(raw, generator))\n"
                "        latents.append(latent.cpu())\n"
                "        logdets.append(logdet.cpu())\n"
                "    latent, logdet = torch.cat(latents), torch.cat(logdets)\n"
                "    dimensions = latent[0].numel()\n"
                "    gaussian_nll = -Normal(0, 1).log_prob(latent).reshape(latent.shape[0], -1).sum(1)\n"
                "    total_nll = gaussian_nll + dimensions * math.log(127.5) - logdet.squeeze(1)\n"
                "    result = moment_summary(latent)\n"
                "    result.update({'checkpoint': str(checkpoint_path), 'epoch': checkpoint['epoch'], 'samples': len(latent),\n"
                "                   'gaussian_nll_per_dim': gaussian_nll.mean().item() / dimensions,\n"
                "                   'neg_logdet_per_dim': -logdet.mean().item() / dimensions,\n"
                "                   'total_nll_per_dim': total_nll.mean().item() / dimensions,\n"
                "                   'bpd': total_nll.mean().item() / (math.log(2) * dimensions)})\n"
                "    return result, model, latent\n\n"
                "runs = {}\n"
                "for name, path, dataset_type in [\n"
                "    ('MNIST baseline 8×1', ROOT / 'checkpoints/mnist/jet.pt', MNISTDataset),\n"
                "    ('MNIST-M baseline 8×1', ROOT / 'checkpoints/mnist_m/jet.pt', MNISTMDataset),\n"
                "]:\n"
                "    result, model, latent = evaluate_legacy(path, dataset_type)\n"
                "    runs[name] = {'result': result, 'model': model, 'latent': latent}\n\n"
                "summary = pd.DataFrame({name: run['result'] for name, run in runs.items()}).T\n"
                "display(summary[['epoch', 'samples', 'bpd', 'gaussian_nll_per_dim', 'neg_logdet_per_dim', 'total_nll_per_dim', 'mean_abs', 'std_avg', 'E[z²]', 'skew_avg', 'excess_kurtosis_avg', 'gaussianity_score']].round(4))\n"
                "output_dir = ROOT / 'outputs/modified_experiments'\n"
                "output_dir.mkdir(parents=True, exist_ok=True)\n"
                "summary.drop(columns=['checkpoint']).to_json(output_dir / 'baseline_legacy_diagnostics.json', orient='index', indent=2)\n"
                "print('Saved:', output_dir / 'baseline_legacy_diagnostics.json')"
            ),
            markdown("## ۳. چهار diagnostic sampling با latentهای ثابت\n\nA: $N(0,I)$؛ B: $\\tau\\epsilon$؛ C: $\\mu+\\sigma\\odot\\epsilon$؛ D: $N(\\mu,\\Sigma)$. همه از یک seed استفاده می‌کنند. `D` با covariance ذخیره‌شدهٔ diagnostics قبلی ساخته می‌شود و فقط برای MNIST اجرا می‌گردد تا نمودار قابل‌خواندن بماند."),
            code(
                "mnist = runs['MNIST baseline 8×1']\n"
                "model, reference = mnist['model'], mnist['latent']\n"
                "stats = torch.load(ROOT / 'outputs/latent_gaussianity_diagnostics/mnist_latent_gaussian_statistics.pt', map_location='cpu', weights_only=False)\n"
                "mean = stats['mean'].reshape(196, 4)\n"
                "std = stats['std'].reshape(196, 4)\n"
                "covariance = stats['covariance'].float()\n"
                "generator = torch.Generator().manual_seed(17)\n"
                "epsilon = torch.randn(64, 196, 4, generator=generator)\n"
                "tau = reference.std(unbiased=False).item()\n"
                "eigenvalues, eigenvectors = torch.linalg.eigh(covariance)\n"
                "covariance_factor = eigenvectors * eigenvalues.clamp_min(1e-6).sqrt().unsqueeze(0)\n"
                "samples = {\n"
                "    'A_standard_normal': epsilon,\n"
                "    'B_isotropic_empirical_scale': tau * epsilon,\n"
                "    'C_diagonal_empirical': mean.unsqueeze(0) + std.unsqueeze(0) * epsilon,\n"
                "    'D_full_empirical_gaussian': (stats['mean'] + torch.randn(64, 784, generator=generator) @ covariance_factor.T).reshape(64, 196, 4),\n"
                "}\n"
                "sampling_rows = []\n"
                "for name, latent in samples.items():\n"
                "    with torch.no_grad():\n"
                "        images, _ = model.inverse(latent.to(DEVICE))\n"
                "    path = save_grid(images, output_dir / f'{name}.png')\n"
                "    sampling_rows.append({'diagnostic': name, 'latent_mean': latent.mean().item(), 'latent_std': latent.std(unbiased=False).item(), 'latent_E[z²]': latent.square().mean().item(), 'grid': str(path)})\n"
                "    print(name, '| mean=', round(latent.mean().item(), 4), '| std=', round(latent.std(unbiased=False).item(), 4), '| E[z²]=', round(latent.square().mean().item(), 4))\n"
                "    display(Image(filename=path))\n"
                "pd.DataFrame(sampling_rows)"
            ),
            markdown("## نتیجهٔ baseline\n\nدر جدول بالا، اگر C/D به‌وضوح بهتر از A باشد و `std_avg` یا `E[z²]` به‌طور محسوسی زیر ۱ باشند، prior استاندارد هنوز با latent distribution تطابق ندارد. نوت‌بوک دوم همان چهار تست را برای A/B/Cِ اصلاح‌شده تکرار می‌کند؛ در آنجا فاصلهٔ A با C/D معیار اصلی موفقیت است."),
        ],
    )


def make_capacity_notebook():
    write(
        "02_capacity_50epoch_learning_comparison.ipynb",
        [
            markdown(
                "# مرحلهٔ ۲ — ظرفیت مدل، ۵۰ epoch، و مقایسهٔ یادگیری\n\n"
                "این نوت‌بوک سه آزمایش A/B/C را با float32، dequantization صحیح، latentهای sampling ثابت، "
                "checkpointهای ۲۵/۵۰ و دو checkpoint برتر اجرا می‌کند. اجرای کامل فقط با CUDA مجاز است؛ "
                "بدون GPU، نوت‌بوک وضعیت را صریح گزارش می‌کند و نتیجهٔ ساختگی تولید نمی‌کند."
            ),
            code(
                "from pathlib import Path\n"
                "import sys\n"
                "ROOT = Path.cwd().resolve()\n"
                "if not (ROOT / 'jet_pytorch').exists():\n"
                "    ROOT = ROOT.parent\n"
                "assert (ROOT / 'jet_pytorch').exists(), 'Run this notebook from the repository root or notebooks/.'\n"
                "sys.path.insert(0, str(ROOT))\n\n"
                "from copy import deepcopy\n"
                "import json\n"
                "from pathlib import Path\n"
                "import pandas as pd\n"
                "import torch\n"
                "from IPython.display import Image, display\n\n"
                "from jet_pytorch import Jet\n"
                "from jet_pytorch.data import MNISTDataset\n"
                "from jet_pytorch.sampling import save_grid\n"
                "from jet_pytorch.training import train_experiment\n"
                "from jet_pytorch.utils import preprocess\n\n"
                "base = json.loads((ROOT / 'configs/mnist.json').read_text())\n"
                "print('CUDA available:', torch.cuda.is_available())"
            ),
            markdown("## ۱. تعریف سه آزمایش\n\nwidth برابر ۱۲۸ باقی می‌ماند؛ تنها شمار coupling و depth تغییر می‌کند. هر run با seed نمونه‌گیری ۰، fixed Gaussianهای یکسانی را در تمام epochها inverse می‌کند."),
            code(
                "EXPERIMENTS = {\n"
                "    'A_8x1': (8, 1),\n"
                "    'B_16x2': (16, 2),\n"
                "    'C_32x2': (32, 2),\n"
                "}\n\n"
                "def experiment_config(name, coupling_layers, block_depth):\n"
                "    config = deepcopy(base)\n"
                "    config['dataset']['root'] = str(ROOT / 'datasets')\n"
                "    config['model'].update({'coupling_layers': coupling_layers, 'block_depth': block_depth, 'block_width': 128, 'num_heads': 4})\n"
                "    config['train'].update({\n"
                "        'device': 'cuda', 'epochs': 50, 'mixed_precision': False, 'matmul_precision': 'highest',\n"
                "        'checkpoint_path': f'checkpoints/mnist_capacity/{name}/jet.pt',\n"
                "    })\n"
                "    config['evaluation'].update({\n"
                "        'output_dir': f'outputs/mnist_capacity/{name}', 'visual_interval': 25, 'visual_count': 16,\n"
                "        'sample_count': 64, 'sample_seed': 0, 'checkpoint_epochs': [25, 50],\n"
                "    })\n"
                "    return config\n\n"
                "plan = pd.DataFrame([{'experiment': name, 'coupling_layers': layers, 'ViT_depth': depth, 'epochs': 50, 'precision': 'float32'} for name, (layers, depth) in EXPERIMENTS.items()])\n"
                "display(plan)"
            ),
            markdown("## ۲. اجرای آموزش\n\nدر پایان هر run، `jet_best_val_bpd.pt` و `jet_best_latent_gaussianity.pt` ذخیره می‌شوند. فایل `jet.pt` آخرین epoch و فایل‌های `jet_epoch_*.pt` checkpointهای مقایسه هستند."),
            code(
                "# Set this to True only when allocating GPU time for all three 50-epoch runs.\n"
                "RUN_FULL_TRAINING = False\n"
                "run_status = []\n"
                "if not RUN_FULL_TRAINING:\n"
                "    run_status = [{'experiment': name, 'status': 'READY — set RUN_FULL_TRAINING=True to launch the 50-epoch run'} for name in EXPERIMENTS]\n"
                "elif not torch.cuda.is_available():\n"
                "    run_status = [{'experiment': name, 'status': 'NOT RUN — CUDA is unavailable in this environment'} for name in EXPERIMENTS]\n"
                "else:\n"
                "    for name, (layers, depth) in EXPERIMENTS.items():\n"
                "        config = experiment_config(name, layers, depth)\n"
                "        checkpoint = train_experiment(config)\n"
                "        run_status.append({'experiment': name, 'status': 'completed', 'last_checkpoint': str(checkpoint)})\n"
                "display(pd.DataFrame(run_status))"
            ),
            markdown("## ۳. جدول نتایج checkpointها\n\nپس از اجرای GPU، این سلول BPD و اجزای likelihood را در checkpointهای موردنظر نشان می‌دهد. `Gaussian NLL / dim`، `-logdet / dim` و `total NLL / dim` همگی بر حسب nat/dim هستند."),
            code(
                "rows = []\n"
                "for name in EXPERIMENTS:\n"
                "    metrics_path = ROOT / f'outputs/mnist_capacity/{name}/metrics.json'\n"
                "    if not metrics_path.exists():\n"
                "        continue\n"
                "    for record in json.loads(metrics_path.read_text()):\n"
                "        if record['epoch'] in {25, 50}:\n"
                "            rows.append({\n"
                "                'experiment': name, 'epoch': record['epoch'], 'val_bpd': record['validation_bpd'],\n"
                "                'Gaussian NLL / dim': record['validation_gaussian_nll_per_dim'],\n"
                "                '-logdet / dim': record['validation_neg_logdet_per_dim'],\n"
                "                'total NLL / dim': record['validation_total_nll_per_dim'],\n"
                "                'mean_abs': record['validation_latent_mean_abs'], 'std_avg': record['validation_latent_std_avg'],\n"
                "                'E[z²]': record['validation_latent_energy'], 'skew': record['validation_latent_skew_avg'],\n"
                "                'excess_kurtosis': record['validation_latent_excess_kurtosis_avg'],\n"
                "                'gaussianity_score': record['validation_gaussianity_score'],\n"
                "            })\n"
                "result_table = pd.DataFrame(rows)\n"
                "display(result_table.round(4) if len(result_table) else pd.DataFrame([{'status': 'No completed capacity run is available yet.'}]))"
            ),
            markdown("## ۴. نمودارهای learning\n\nهدف فقط کاهش BPD نیست: `std_avg→1`، `E[z²]→1` و `mean_abs→0` باید همراه با آن رخ دهند. این سلول نمودار هر run موفق را می‌سازد."),
            code(
                "import matplotlib.pyplot as plt\n\n"
                "for name in EXPERIMENTS:\n"
                "    metrics_path = ROOT / f'outputs/mnist_capacity/{name}/metrics.json'\n"
                "    if not metrics_path.exists():\n"
                "        continue\n"
                "    frame = pd.DataFrame(json.loads(metrics_path.read_text()))\n"
                "    figure, axes = plt.subplots(1, 2, figsize=(12, 4))\n"
                "    axes[0].plot(frame.epoch, frame.validation_bpd, label='validation BPD')\n"
                "    axes[0].set(title=f'{name}: validation likelihood', xlabel='epoch'); axes[0].grid(alpha=.25); axes[0].legend()\n"
                "    axes[1].plot(frame.epoch, frame.validation_latent_std_avg, label='std_avg')\n"
                "    axes[1].plot(frame.epoch, frame.validation_latent_energy, label='E[z²]')\n"
                "    axes[1].axhline(1, color='black', linestyle='--', linewidth=1, label='N(0,I) target')\n"
                "    axes[1].set(title=f'{name}: latent Gaussianity', xlabel='epoch'); axes[1].grid(alpha=.25); axes[1].legend()\n"
                "    plt.show()"
            ),
            markdown("## ۵. sampling diagnostic نهایی\n\nبرای هر مدل موفق، این سلول چهار grid مربوط به همان checkpoint منتخب را از latentهای A/B/C/D می‌سازد. تفسیر موفقیت: کیفیت A باید به C/D نزدیک شود؛ اگر C/D همچنان به‌وضوح بهتر باشند، prior هنوز تطابق ندارد."),
            code(
                "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
                "for name in EXPERIMENTS:\n"
                "    directory = ROOT / f'outputs/mnist_capacity/{name}'\n"
                "    checkpoint_path = ROOT / f'checkpoints/mnist_capacity/{name}/jet_best_latent_gaussianity.pt'\n"
                "    if not checkpoint_path.exists():\n"
                "        print(name, ': no selected checkpoint yet.')\n"
                "        continue\n"
                "    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)\n"
                "    model = Jet(**checkpoint['model_config']).to(device)\n"
                "    model.load_state_dict(checkpoint['model'])\n"
                "    model.eval()\n"
                "    torch.manual_seed(2026)\n"
                "    raw = MNISTDataset(ROOT / 'datasets', 'test').images[:2048].to(device)\n"
                "    with torch.no_grad():\n"
                "        reference, _ = model(preprocess(raw.float().div(255)))\n"
                "    reference = reference.cpu().reshape(2048, -1)\n"
                "    mean, std = reference.mean(0), reference.std(0, unbiased=False).clamp_min(1e-6)\n"
                "    centered = reference - mean\n"
                "    covariance = centered.T @ centered / (len(reference) - 1)\n"
                "    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)\n"
                "    covariance_factor = eigenvectors * eigenvalues.clamp_min(1e-6).sqrt().unsqueeze(0)\n"
                "    generator = torch.Generator().manual_seed(17)\n"
                "    epsilon = torch.randn(64, mean.numel(), generator=generator)\n"
                "    diagnostics = {\n"
                "        'A_standard_normal': epsilon,\n"
                "        'B_isotropic_empirical_scale': reference.std(unbiased=False) * epsilon,\n"
                "        'C_diagonal_empirical': mean + std * epsilon,\n"
                "        'D_full_empirical_gaussian': mean + torch.randn(64, mean.numel(), generator=generator) @ covariance_factor.T,\n"
                "    }\n"
                "    sampling_dir = directory / 'sampling_diagnostics'\n"
                "    sampling_dir.mkdir(parents=True, exist_ok=True)\n"
                "    print(name, '| selected epoch:', checkpoint['epoch'])\n"
                "    for label, latent in diagnostics.items():\n"
                "        with torch.no_grad():\n"
                "            images, _ = model.inverse(latent.reshape(64, 196, 4).to(device))\n"
                "        image_path = save_grid(images, sampling_dir / f'{label}.png')\n"
                "        print(label, '| std=', round(latent.std(unbiased=False).item(), 4), '| E[z²]=', round(latent.square().mean().item(), 4))\n"
                "        display(Image(filename=image_path))"
            ),
            markdown("## معیار تصمیم\n\nمدل برنده صرفاً کمترین `val_bpd` نیست. checkpointی را ترجیح دهید که هم BPD رقابتی دارد و هم `gaussianity_score` کم، و در gridهای ثابت A به C/D نزدیک است. اگر C32×2 هنوز کافی نبود، فقط سپس 32×4 را با همین پروتکل اضافه کنید."),
        ],
    )


if __name__ == "__main__":
    make_baseline_notebook()
    make_capacity_notebook()
    print("Wrote experiment notebooks to", NOTEBOOKS)
