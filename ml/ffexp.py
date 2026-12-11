"""
ffexp.py — допоміжний код для ноутбука «Forward-Forward проти backpropagation».

Тут лежить уся «важка» логіка, а в ноутбуці залишаються лише виклики:
  * завантаження MNIST;
  * Forward-Forward (FF) мережа та звичайна backprop-мережа (BP);
  * кеш результатів (щоб довгі запуски не рахувати двічі);
  * вимірювання пам'яті, представлень шарів, перевірки коректності.
"""
import os, json, time, struct, gzip, hashlib, urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# 0. Налаштування середовища
# ----------------------------------------------------------------------------
MEAN, STD = 0.1307, 0.3081          # стандартна нормалізація MNIST
X_MAX = (1 - MEAN) / STD            # найбільше значення пікселя після нормалізації
RESULTS_DIR = "results_full"        # папка кешу (ноутбук змінює її залежно від QUICK)
DEADLINE = None                     # службове: час (unix), після якого не стартуємо нових запусків


class TimeUp(Exception):
    """Службовий виняток: використовується лише для запуску довгих обчислень частинами."""


def set_seed(seed):
    """Фіксуємо всі генератори випадкових чисел, щоб запуск можна було повторити."""
    torch.manual_seed(seed)
    np.random.seed(seed)


# ----------------------------------------------------------------------------
# 1. Дані MNIST
# ----------------------------------------------------------------------------
_MIRROR = "https://raw.githubusercontent.com/golbin/TensorFlow-MNIST/master/mnist/data/"
_FILES = ["train-images-idx3-ubyte", "train-labels-idx1-ubyte",
          "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"]


def _read_idx(path):
    """Читає файл у форматі IDX (так зберігається MNIST)."""
    with open(path, "rb") as f:
        buf = f.read()
    if "images" in path:
        _, n, r, c = struct.unpack(">IIII", buf[:16])
        return np.frombuffer(buf, np.uint8, offset=16).reshape(n, r * c)
    return np.frombuffer(buf, np.uint8, offset=8)


def get_mnist(root="data"):
    """
    Повертає (x_train, y_train, x_test, y_test) як тензори, піксельні значення нормалізовані.
    Спершу пробує torchvision; якщо його немає або немає інтернету — бере файли з дзеркала на GitHub.
    """
    source = None
    try:
        from torchvision import datasets
        tr = datasets.MNIST(root, train=True, download=True)
        te = datasets.MNIST(root, train=False, download=True)
        xtr, ytr = tr.data.reshape(-1, 784).float() / 255, tr.targets.long()
        xte, yte = te.data.reshape(-1, 784).float() / 255, te.targets.long()
        source = "torchvision"
    except Exception:
        os.makedirs(root, exist_ok=True)
        for name in _FILES:
            p = os.path.join(root, name)
            if not os.path.exists(p):
                urllib.request.urlretrieve(_MIRROR + name + ".gz", p + ".gz")
                with gzip.open(p + ".gz", "rb") as g, open(p, "wb") as o:
                    o.write(g.read())
        xtr = torch.tensor(_read_idx(os.path.join(root, _FILES[0])), dtype=torch.float32) / 255
        ytr = torch.tensor(_read_idx(os.path.join(root, _FILES[1])), dtype=torch.long)
        xte = torch.tensor(_read_idx(os.path.join(root, _FILES[2])), dtype=torch.float32) / 255
        yte = torch.tensor(_read_idx(os.path.join(root, _FILES[3])), dtype=torch.long)
        source = "файли MNIST з дзеркала GitHub"
    return (xtr - MEAN) / STD, ytr, (xte - MEAN) / STD, yte, source


# ----------------------------------------------------------------------------
# 2. Кеш результатів
# ----------------------------------------------------------------------------
def cached(name, fn, **cfg):
    """
    Рахує fn(**cfg) один раз і зберігає результат у JSON.
    Ім'я файлу = name + хеш конфігурації, тому інша конфігурація — інший файл.
    Видаліть папку з кешем, щоб усе перерахувати з нуля.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    key = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]
    path = os.path.join(RESULTS_DIR, f"{name}_{key}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    if DEADLINE is not None and time.time() > DEADLINE:
        raise TimeUp(name)
    out = fn(**cfg)
    out["cfg"] = cfg
    with open(path, "w") as f:
        json.dump(out, f)
    return out


# ----------------------------------------------------------------------------
# 3. Forward-Forward
# ----------------------------------------------------------------------------
def embed_label(x, y):
    """Вбудовує мітку: перші 10 пікселів обнуляються, піксель №y дорівнює максимуму (one-hot)."""
    x = x.clone()
    x[:, :10] = 0.0
    x[torch.arange(len(x)), y] = X_MAX
    return x


def embed_neutral(x):
    """«Нейтральна» мітка (усі 10 пікселів однакові) — як у статті Хінтона (там 0.1 для кожного)."""
    x = x.clone()
    x[:, :10] = 0.1 * X_MAX
    return x


class FFLayer(nn.Module):
    """Один шар FF: лінійне перетворення + ReLU, власний оптимізатор і власна локальна втрата."""

    def __init__(self, d_in, d_out, theta, lr):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)
        self.theta = theta
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)

    def forward(self, x):
        # нормалізація довжини вектора: наступний шар не бачить goodness попереднього,
        # а отримує лише «напрямок» вектора активацій
        x = x / (x.norm(dim=1, keepdim=True) + 1e-4)
        return F.relu(self.lin(x))

    @staticmethod
    def goodness(h):
        """goodness = сума квадратів активацій шару (для кожного прикладу окремо)."""
        return h.pow(2).sum(dim=1)

    def local_loss(self, g_pos, g_neg):
        """Позитивні мають бути вище порога, негативні — нижче: softplus(θ-g_pos) і softplus(g_neg-θ)."""
        return F.softplus(torch.cat([self.theta - g_pos, g_neg - self.theta])).mean()

    def train_step(self, x_pos, x_neg):
        h_pos, h_neg = self.forward(x_pos), self.forward(x_neg)
        loss = self.local_loss(self.goodness(h_pos), self.goodness(h_neg))
        self.opt.zero_grad()
        loss.backward()      # градієнт обчислюється лише всередині цього шару
        self.opt.step()
        # detach: наступний шар отримує числа, але не «прив'язаний» графом до цього шару
        return h_pos.detach(), h_neg.detach(), loss.item()


class FFNet(nn.Module):
    def __init__(self, dims, theta=10.0, lr=0.01, skip_first=True, neg_mode="random"):
        super().__init__()
        self.layers = nn.ModuleList([FFLayer(dims[i], dims[i + 1], theta, lr) for i in range(len(dims) - 1)])
        # як у Хінтона, перший шар не враховуємо в передбаченні (якщо шарів більше за один)
        self.skip_first = skip_first and len(self.layers) > 1
        self.neg_mode = neg_mode

    @torch.no_grad()
    def scores(self, x):
        """Сумарна goodness для кожного з 10 кандидатів-міток. Форма: [N, 10]."""
        out = []
        for c in range(10):
            h = embed_label(x, torch.full((len(x),), c, dtype=torch.long))
            g = torch.zeros(len(x))
            for i, l in enumerate(self.layers):
                h = l(h)
                if not (self.skip_first and i == 0):
                    g = g + l.goodness(h)
            out.append(g)
        return torch.stack(out, 1)

    def predict(self, x):
        return self.scores(x).argmax(1)

    def make_negative_labels(self, x, y):
        """Спосіб генерації негативних даних (мітки, які НЕ збігаються з правильною)."""
        if self.neg_mode == "random":      # випадкова неправильна мітка
            return (y + torch.randint(1, 10, y.shape)) % 10
        if self.neg_mode == "next":        # завжди «наступна» мітка (y+1)
            return (y + 1) % 10
        if self.neg_mode == "hard":        # неправильна мітка, яку мережа зараз вважає найкращою
            s = self.scores(x)
            s[torch.arange(len(y)), y] = -float("inf")
            return s.argmax(1)
        raise ValueError(self.neg_mode)

    def train_batch(self, x, y):
        y_neg = self.make_negative_labels(x, y)
        h_pos, h_neg = embed_label(x, y), embed_label(x, y_neg)
        for l in self.layers:                       # кожен шар вчиться окремо
            h_pos, h_neg, _ = l.train_step(h_pos, h_neg)


def accuracy(pred_fn, x, y, bs=5000):
    with torch.no_grad():
        return sum((pred_fn(x[i:i + bs]) == y[i:i + bs]).sum().item() for i in range(0, len(x), bs)) / len(x)


def train_ff(data, dims, theta=10.0, lr=0.01, epochs=10, bs=500, seed=0, neg_mode="random",
             skip_first=True, shuffle_labels=False, eval_every=1, save_model=None):
    """
    Навчання FF. data = (x_train, y_train, x_eval, y_eval).
    Повертає історію точності (hist), накопичений час навчання без оцінки (times) тощо.
    """
    set_seed(seed)
    xtr, ytr, xev, yev = data
    if shuffle_labels:                       # контрольний експеримент: мітки перемішані
        ytr = ytr[torch.randperm(len(ytr))]
    net = FFNet(list(dims), theta, lr, skip_first, neg_mode)
    hist, times, t_train = [], [], 0.0
    for ep in range(epochs):
        t0 = time.time()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), bs):
            idx = perm[i:i + bs]
            net.train_batch(xtr[idx], ytr[idx])
        t_train += time.time() - t0
        times.append(t_train)
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            hist.append(accuracy(net.predict, xev, yev))
        else:
            hist.append(None)
    if save_model:
        torch.save(net.state_dict(), os.path.join(RESULTS_DIR, save_model))
    n_params = sum(p.numel() for p in net.parameters())
    return dict(hist=hist, times=times, final=hist[-1], train_time=t_train, n_params=n_params)


# ----------------------------------------------------------------------------
# 4. Backpropagation (така сама архітектура + лінійна голова на 10 класів)
# ----------------------------------------------------------------------------
def make_bp(dims):
    layers = []
    for i in range(len(dims) - 1):
        layers += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU()]
    return nn.Sequential(*layers, nn.Linear(dims[-1], 10))


def train_bp(data, dims, lr=0.001, epochs=10, bs=500, seed=0, shuffle_labels=False,
             eval_every=1, save_model=None):
    set_seed(seed)
    xtr, ytr, xev, yev = data
    if shuffle_labels:
        ytr = ytr[torch.randperm(len(ytr))]
    net = make_bp(list(dims))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    hist, times, t_train = [], [], 0.0
    for ep in range(epochs):
        t0 = time.time()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(net(xtr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        t_train += time.time() - t0
        times.append(t_train)
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            hist.append(accuracy(lambda x: net(x).argmax(1), xev, yev))
        else:
            hist.append(None)
    if save_model:
        torch.save(net.state_dict(), os.path.join(RESULTS_DIR, save_model))
    n_params = sum(p.numel() for p in net.parameters())
    return dict(hist=hist, times=times, final=hist[-1], train_time=t_train, n_params=n_params)


def load_ff(dims, path, theta=10.0):
    net = FFNet(list(dims), theta=theta)
    net.load_state_dict(torch.load(os.path.join(RESULTS_DIR, path)))
    return net


def load_bp(dims, path):
    net = make_bp(list(dims))
    net.load_state_dict(torch.load(os.path.join(RESULTS_DIR, path)))
    return net


# ----------------------------------------------------------------------------
# 5. Статистика за seed і допоміжні функції для таблиць
# ----------------------------------------------------------------------------
def mean_std(vals):
    a = np.array(vals, dtype=float)
    return float(a.mean()), float(a.std(ddof=0))   # std без поправки (ddof=0), для простоти


def epochs_to_reach(hist, target):
    """Перша епоха (з 1), на якій точність >= target; None, якщо не досягнуто."""
    for i, a in enumerate(hist):
        if a is not None and a >= target:
            return i + 1
    return None


def time_to_reach(hist, times, target):
    e = epochs_to_reach(hist, target)
    return None if e is None else times[e - 1]


# ----------------------------------------------------------------------------
# 6. Вимірювання пам'яті
# ----------------------------------------------------------------------------
def _saved_bytes(fn):
    """
    Виконує fn() і підраховує, скільки байтів autograd зберіг «для зворотного проходу».
    Кожну область пам'яті рахуємо один раз (за адресою даних).
    """
    seen, total = set(), [0]

    def pack(t):
        st = t.untyped_storage()
        key = st.data_ptr()
        if key not in seen:
            seen.add(key)
            total[0] += st.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn()
    return total[0]


def memory_bp(dims, bs):
    """Скільки байтів зберігає звичайний backprop під час одного кроку навчання."""
    net = make_bp(list(dims))
    x, y = torch.randn(bs, dims[0]), torch.randint(0, 10, (bs,))
    return _saved_bytes(lambda: F.cross_entropy(net(x), y))


def memory_ff(dims, bs):
    """
    FF: шари навчаються по черзі, тож у кожен момент зберігається лише те,
    що потрібно ОДНОМУ шару (для pos і neg прикладів). Повертає (пік по шарах, сума по шарах).
    """
    net = FFNet(list(dims))
    xp, xn = torch.randn(bs, dims[0]), torch.randn(bs, dims[0])
    per_layer = []
    for l in net.layers:
        def step():
            hp, hn = l(xp), l(xn)
            l.local_loss(l.goodness(hp), l.goodness(hn))
        per_layer.append(_saved_bytes(step))
        with torch.no_grad():
            xp, xn = l(xp), l(xn)
    return max(per_layer), sum(per_layer)


# ----------------------------------------------------------------------------
# 7. Представлення шарів
# ----------------------------------------------------------------------------
@torch.no_grad()
def features_ff(net, x):
    """Активації кожного шару FF при нейтральній мітці (без витоку справжньої мітки)."""
    h, feats = embed_neutral(x), []
    for l in net.layers:
        h = l(h)
        feats.append(h.clone())
    return feats


@torch.no_grad()
def features_bp(net, x):
    """Активації прихованих шарів (після ReLU) звичайної мережі."""
    feats, h = [], x
    for m in list(net)[:-1]:
        h = m(h)
        if isinstance(m, nn.ReLU):
            feats.append(h.clone())
    return feats


def linear_probe(ftr, ytr, fte, yte, lam=1.0):
    """
    «Лінійний зонд»: наскільки добре класи розділяються ЛІНІЙНО на цих ознаках.
    Ridge-регресія на one-hot мітки (розв'язок у замкненій формі, швидко і без випадковості).
    """
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    a, b = (ftr - mu) / sd, (fte - mu) / sd
    a = torch.cat([a, torch.ones(len(a), 1)], 1)
    b = torch.cat([b, torch.ones(len(b), 1)], 1)
    t = F.one_hot(ytr, 10).float()
    w = torch.linalg.solve(a.T @ a + lam * torch.eye(a.shape[1]), a.T @ t)
    return (b @ w).argmax(1).eq(yte).float().mean().item()


# ----------------------------------------------------------------------------
# 8. Перевірки коректності (виводять результат, а також повертають True/False)
# ----------------------------------------------------------------------------
def check_label_embedding(x, y):
    """Перевірка: у перших 10 пікселях рівно один «увімкнений» (піксель №y), решта зображення не змінена."""
    e = embed_label(x, y)
    ok_label = bool((e[:, :10].argmax(1) == y).all()) and bool(torch.allclose(e[:, :10].sum(1), torch.full((len(x),), X_MAX)))
    ok_rest = torch.equal(e[:, 10:], x[:, 10:])
    return ok_label, ok_rest


def check_manual_gradient(seed=0):
    """
    Порівнюємо градієнт, який рахує PyTorch, з градієнтом, виведеним вручну.
    Втрата шару: L = mean( softplus(θ-g_pos), softplus(g_neg-θ) ),  g = Σ h²,  h = ReLU(Wx+b).
    Вручну: dL/dg = ∓σ(...)/(2B),  dg/dz = 2h (бо h=0 там, де ReLU закритий), далі dW = dzᵀ·x_norm.
    """
    torch.manual_seed(seed)
    B, d_in, d_out, theta = 8, 12, 7, 3.0
    layer = FFLayer(d_in, d_out, theta, lr=0.01).double()
    xp, xn = torch.randn(B, d_in).double(), torch.randn(B, d_in).double()
    hp, hn = layer(xp), layer(xn)
    loss = layer.local_loss(layer.goodness(hp), layer.goodness(hn))
    loss.backward()
    # вручну
    with torch.no_grad():
        n = lambda x: x / (x.norm(dim=1, keepdim=True) + 1e-4)
        gp, gn = hp.pow(2).sum(1), hn.pow(2).sum(1)
        dgp = -torch.sigmoid(theta - gp) / (2 * B)
        dgn = torch.sigmoid(gn - theta) / (2 * B)
        dzp, dzn = dgp[:, None] * 2 * hp, dgn[:, None] * 2 * hn
        dW = dzp.T @ n(xp) + dzn.T @ n(xn)
        db = dzp.sum(0) + dzn.sum(0)
    err_w = (layer.lin.weight.grad - dW).abs().max().item()
    err_b = (layer.lin.bias.grad - db).abs().max().item()
    return err_w, err_b


def check_locality(seed=0):
    """Навчання шару 2 не повинно чіпати шар 1 (немає градієнта між шарами)."""
    torch.manual_seed(seed)
    net = FFNet([784, 50, 50])
    x, y = torch.randn(64, 784), torch.randint(0, 10, (64,))
    w1_before = net.layers[0].lin.weight.clone()
    w2_before = net.layers[1].lin.weight.clone()
    hp, hn = embed_label(x, y), embed_label(x, (y + 1) % 10)
    hp, hn, _ = net.layers[0].train_step(hp, hn)             # крок лише шару 1
    w2_same_after_layer1 = torch.equal(net.layers[1].lin.weight, w2_before)
    w1_mid = net.layers[0].lin.weight.clone()
    net.layers[1].train_step(hp, hn)                          # крок лише шару 2
    w1_same_after_layer2 = torch.equal(net.layers[0].lin.weight, w1_mid)
    w1_changed_by_layer1 = not torch.equal(w1_before, w1_mid)
    no_grad_leak = (hp.requires_grad is False) and (hn.requires_grad is False)
    return w2_same_after_layer1, w1_same_after_layer2, w1_changed_by_layer1, no_grad_leak


@torch.no_grad()
def goodness_stats(net, x, y):
    """Середня goodness позитивних і негативних прикладів у кожному шарі і частка прикладів з правильного боку порога."""
    y_neg = (y + torch.randint(1, 10, y.shape)) % 10
    hp, hn = embed_label(x, y), embed_label(x, y_neg)
    rows = []
    for l in net.layers:
        hp, hn = l(hp), l(hn)
        gp, gn = l.goodness(hp), l.goodness(hn)
        rows.append(dict(g_pos=gp.mean().item(), g_neg=gn.mean().item(),
                         pos_above=(gp > l.theta).float().mean().item(),
                         neg_below=(gn < l.theta).float().mean().item()))
    return rows


# ----------------------------------------------------------------------------
# 9. Зручні обгортки: запуск із кешем, форматування таблиць, метрики представлень
# ----------------------------------------------------------------------------
class Runner:
    """Запускає навчання FF/BP з кешем. Зберігає дані та «типові» гіперпараметри, щоб у ноутбуці були короткі виклики."""

    def __init__(self, data, tag, theta, lr_ff, lr_bp, bs=500):
        self.data, self.tag, self.theta, self.lr_ff, self.lr_bp, self.bs = data, tag, theta, lr_ff, lr_bp, bs

    def ff(self, seed, epochs, dims=(784, 500, 500), theta=None, lr=None, neg="random",
           eval_every=1, save=False, shuffle=False):
        cfg = dict(tag=self.tag, dims=list(dims), theta=float(theta if theta is not None else self.theta),
                   lr=float(lr if lr is not None else self.lr_ff), epochs=epochs, bs=self.bs, seed=seed,
                   neg_mode=neg, skip_first=True, shuffle_labels=shuffle, eval_every=eval_every,
                   save_model=f"ff_{self.tag}_s{seed}.pt" if save else None)
        return cached("ff", lambda tag, **c: train_ff(self.data, **c), **cfg)

    def bp(self, seed, epochs, dims=(784, 500, 500), lr=None, eval_every=1, save=False, shuffle=False):
        cfg = dict(tag=self.tag, dims=list(dims), lr=float(lr if lr is not None else self.lr_bp), epochs=epochs,
                   bs=self.bs, seed=seed, shuffle_labels=shuffle, eval_every=eval_every,
                   save_model=f"bp_{self.tag}_s{seed}.pt" if save else None)
        return cached("bp", lambda tag, **c: train_bp(self.data, **c), **cfg)


def pm(vals, scale=1.0, d=2):
    """Рядок «середнє ± std» (std без поправки). scale=100 для відсотків."""
    m, s = mean_std([v * scale for v in vals])
    return f"{m:.{d}f} ± {s:.{d}f}"


def fmt_reach(vals):
    """Підсумок «за скільки епох/секунд досягнуто цілі» за всіма seed; None — ціль не досягнута."""
    ok = [v for v in vals if v is not None]
    if not ok:
        return "не досягнуто"
    m = float(np.mean(ok))
    return f"{m:.1f}" if len(ok) == len(vals) else f"{m:.1f} ({len(ok)} з {len(vals)})"


def tsne_cached(tag, feats, seed=0):
    """t-SNE (спершу PCA до 50 вимірів, як зазвичай) з кешем: це найповільніша частина аналізу представлень."""
    def run(tag, seed, n):
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
        z = feats.numpy()
        z = PCA(n_components=min(50, z.shape[1]), random_state=seed).fit_transform(z)
        xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=seed).fit_transform(z)
        return dict(xy=xy.tolist())
    return np.array(cached("tsne", run, tag=tag, seed=seed, n=len(feats))["xy"])


def rep_metrics(feats, y, n_sil=1000):
    """Прості метрики представлень: % нульових активацій, частка дисперсії у 2 перших PCA-компонентах, silhouette."""
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    z = feats.numpy()
    zero = float((z == 0).mean() * 100)
    var2 = float(PCA(n_components=2, random_state=0).fit(z).explained_variance_ratio_.sum() * 100)
    sil = float(silhouette_score(z[:n_sil], y[:n_sil].numpy()))
    return dict(zero_pct=zero, pca2_var=var2, silhouette=sil)
