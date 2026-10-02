import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC

C_LIST = [0.01, 0.1, 1, 2, 3, 5]
KERNELS = ['linear', 'poly', 'rbf']


def run_svm(kernel, C, train_data, train_label, test_data, test_label):
    """Train one model on the full feature space and collect statistics."""
    clf = SVC(kernel=kernel, C=C)
    clf.fit(train_data, train_label)
    return {
        'kernel': kernel,
        'C': C,
        'train_acc': clf.score(train_data, train_label),
        'test_acc': clf.score(test_data, test_label),
        'n_sv': int(clf.n_support_.sum()),
        'sv_per_class': clf.n_support_.tolist(),
        'n_train': len(train_label),
    }


def print_table(results, title):
    print(f"\n=== {title} ===")
    print(f"{'kernel':<8}{'C':>6}{'train acc':>11}{'test acc':>10}{'#SV':>7}{'SV %':>8}  SV per class")
    for r in results:
        print(f"{r['kernel']:<8}{r['C']:>6}{r['train_acc']:>11.4f}{r['test_acc']:>10.4f}"
              f"{r['n_sv']:>7}{100 * r['n_sv'] / r['n_train']:>7.1f}%  {r['sv_per_class']}")


def plot_c_accuracy(results):
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(C_LIST, [r['train_acc'] for r in results], 'o--', label='train acc')
    ax1.plot(C_LIST, [r['test_acc'] for r in results], 'o-', label='test acc')
    ax1.set_xscale('log')
    ax1.set_xlabel('C (log scale)')
    ax1.set_ylabel('accuracy')
    ax2 = ax1.twinx()
    ax2.plot(C_LIST, [r['n_sv'] for r in results], 's-', color='tab:red', label='#SV')
    ax2.set_ylabel('total support vectors', color='tab:red')
    lines = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    ax1.legend(lines, [l.get_label() for l in lines], loc='center right')
    ax1.set_title('Linear SVM: accuracy and #SV vs C')
    fig.tight_layout()
    fig.savefig('svm_c_summary.png', dpi=150)
    plt.show()


def plot_kernel_accuracy(results):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(KERNELS))
    a1.bar(x - 0.2, [r['train_acc'] for r in results], 0.4, label='train acc')
    a1.bar(x + 0.2, [r['test_acc'] for r in results], 0.4, label='test acc')
    a1.set_xticks(x)
    a1.set_xticklabels(KERNELS)
    a1.set_ylabel('accuracy')
    a1.legend()
    a1.set_title('Accuracy by kernel')
    a2.bar(x, [r['n_sv'] for r in results], color='tab:red')
    a2.set_xticks(x)
    a2.set_xticklabels(KERNELS)
    a2.set_ylabel('total support vectors')
    a2.set_title('#SV by kernel')
    fig.tight_layout()
    fig.savefig('svm_kernel_summary.png', dpi=150)
    plt.show()


def plot_boundaries(train_data, train_label, settings, title, fname):
    """
    Decision regions of the trained models in the original 2D feature space
    (symmetry and average intensity). The models are identical to the ones
    used for the reported accuracies, so no projection is needed.
    """
    X2 = np.asarray(train_data)
    _, y = np.unique(np.asarray(train_label), return_inverse=True)

    pad = 0.1 * (X2.max(axis=0) - X2.min(axis=0))
    xx, yy = np.meshgrid(
        np.linspace(X2[:, 0].min() - pad[0], X2[:, 0].max() + pad[0], 250),
        np.linspace(X2[:, 1].min() - pad[1], X2[:, 1].max() + pad[1], 250))
    grid = np.c_[xx.ravel(), yy.ravel()]

    n = len(settings)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.2 * rows), squeeze=False)
    for ax, (kernel, C) in zip(axes.ravel(), settings):
        clf = SVC(kernel=kernel, C=C).fit(X2, y)
        zz = clf.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, zz, alpha=0.25, cmap='tab10')
        ax.scatter(X2[:, 0], X2[:, 1], c=y, cmap='tab10', s=12, edgecolor='none')
        ax.scatter(clf.support_vectors_[:, 0], clf.support_vectors_[:, 1],
                   s=45, facecolors='none', edgecolors='k', linewidths=0.6)
        ax.set_title(f"{kernel}, C={C}  (#SV = {int(clf.n_support_.sum())})")
        ax.set_xlabel('symmetry')
        ax.set_ylabel('average intensity')
    for ax in axes.ravel()[n:]:
        ax.axis('off')
    fig.suptitle(title + "\n(circled points are support vectors)")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.show()


def svm_with_diff_c(train_label, train_data, test_label, test_data):
    '''
    Use different value of cost c to train a svm model. Then apply the trained model
    on testing label and data.

    The value of cost c you need to try is listing as follow:
    c = [0.01, 0.1, 1, 2, 3, 5]
    Please set kernel to 'linear' and keep other parameter options as default.
    No return value is needed
    '''

    ### YOUR CODE HERE

    results = [
        run_svm(
            'linear',
            C,
            train_data,
            train_label,
            test_data,
            test_label
        ) for C in C_LIST
    ]
    print_table(results, "SVM with different C-values")
    plot_c_accuracy(results)
    plot_boundaries(
        train_data,
        train_label,
        [('linear', C) for C in C_LIST],
        'Linear SVM decision regions for different C', 'svm_c_boundaries.png'
    )

    ### END YOUR CODE


def svm_with_diff_kernel(train_label, train_data, test_label, test_data):
    '''
    Use different kernel to train a svm model. Then apply the trained model
    on testing label and data.

    The kernel you need to try is listing as follow:
    'linear': linear kernel
    'poly': polynomial kernel
    'rbf': radial basis function kernel
    Please keep other parameter options as default.
    No return value is needed
    '''

    ### YOUR CODE HERE

    results = [
        run_svm(
            K,
            1.0,    # C=1.0 is the SVC default
            train_data,
            train_label,
            test_data,
            test_label
        ) for K in KERNELS
    ]
    print_table(results, "SVM with different kernels")
    plot_kernel_accuracy(results)
    plot_boundaries(
        train_data,
        train_label,
        [(K, 1.0) for K in KERNELS],
        'Decision regions for different kernels', 'svm_kernel_boundaries.png'
    )

    ### END YOUR CODE
