"""Matplotlib visualizations for the supplied Iris classifier pipeline."""
import numpy as np
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.cm import ScalarMappable

CLASS_COLORS = ["#4C78A8", "#F2CF5B", "#E45756"]
CLASS_MAP = ListedColormap(CLASS_COLORS)

def plot_regions(ax, xx, yy, region, X, y):
    ax.contourf(xx, yy, region, levels=np.arange(-0.5, 3.5), cmap=CLASS_MAP, alpha=.3)
    for k, (name, color) in enumerate(zip(("setosa", "versicolor", "virginica"), CLASS_COLORS)):
        m=y==k; ax.scatter(X[m,0],X[m,1],s=26,c=color,edgecolors="white",linewidths=.4,label=name,zorder=3)
    ax.set(xlabel="Petal length (cm)",ylabel="Petal width (cm)",title="Predicted class regions")
    ax.legend(title="Observed species",fontsize=8)

def plot_probabilities(axes, xx, yy, probabilities, class_names):
    for i,(ax,name) in enumerate(zip(axes,class_names)):
        im=ax.contourf(xx,yy,probabilities[...,i],levels=np.linspace(0,1,11),cmap="viridis",vmin=0,vmax=1)
        ax.set(xlabel="Petal length (cm)",ylabel="Petal width (cm)",title=f"P({name})")
        cb=ax.figure.colorbar(im,ax=ax,ticks=np.linspace(0,1,6),pad=.03);cb.set_label("Predicted probability")

def plot_boundary_3d(ax, model, X, y):
    w=np.asarray(model.coef_).ravel(); b=float(model.intercept_[0])
    a,c=np.meshgrid(np.linspace(X[:,0].min(),X[:,0].max(),35),np.linspace(X[:,1].min(),X[:,1].max(),35))
    if abs(w[2])<1e-12: raise ValueError("Cannot solve the linear boundary for petal width")
    z=-(b+w[0]*a+w[1]*c)/w[2]
    ax.plot_surface(a,c,z,color="#7A5195",alpha=.35,edgecolor="none")
    for label,name,color in zip(model.classes_,("versicolor","virginica"),CLASS_COLORS[1:]):
        m=y==label;ax.scatter(X[m,0],X[m,1],X[m,2],c=color,s=24,edgecolor="black",linewidth=.3,label=name)
    ax.set(xlabel="Sepal width (cm)",ylabel="Petal length (cm)",zlabel="Petal width (cm)",title="Decision boundary: P(virginica)=0.5")
    ax.legend(fontsize=8)

def plot_probability_3d(ax, model, X, y):
    ranges=[np.linspace(X[:,i].min(),X[:,i].max(),n) for i,n in enumerate((16,16,12))]
    g=np.meshgrid(*ranges,indexing="ij"); probes=np.column_stack([v.ravel() for v in g])
    ci=int(np.flatnonzero(model.classes_==2)[0]); p=model.predict_proba(probes)[:,ci]
    # Subsample each grid axis evenly; flat strides can create a skewed lattice.
    sample_mask=np.zeros(g[0].shape,dtype=bool)
    sample_mask[::2,::2,::2]=True
    selected=sample_mask.ravel()
    ax.scatter(*probes[selected].T,c=p[selected],cmap="viridis",norm=Normalize(0,1),s=15,alpha=.5)
    for lab,name,color in zip(model.classes_,("versicolor","virginica"),CLASS_COLORS[1:]):
        m=y==lab;ax.scatter(X[m,0],X[m,1],X[m,2],c=color,s=22,edgecolor="black",linewidth=.3,label=name)
    cb=ax.figure.colorbar(ScalarMappable(norm=Normalize(0,1),cmap="viridis"),ax=ax,pad=.12,ticks=np.linspace(0,1,6));cb.set_label("P(virginica)")
    ax.set(xlabel="Sepal width (cm)",ylabel="Petal length (cm)",zlabel="Petal width (cm)",title="Virginica probability probes")
    ax.legend(fontsize=8)


def plot_learning_replay(axes, states, history, scaler, X, y):
    """Task 4: replay four saved classifier states and show recorded accuracy."""
    weights, biases = states["weights"], states["biases"]
    if weights.shape[0] != len(history) or biases.shape[0] != len(history):
        raise ValueError("Saved model states and accuracy history have different lengths")
    gx, gy = np.meshgrid(np.linspace(0.6, 7.3, 100), np.linspace(-0.1, 2.8, 80))
    raw_grid = np.column_stack((gx.ravel(), gy.ravel()))
    scaled_grid = scaler.transform(raw_grid)
    epochs = np.unique(np.linspace(0, len(history) - 1, 4, dtype=int))
    for ax, epoch in zip(axes[:4], epochs):
        logits = scaled_grid @ weights[epoch] + biases[epoch]
        pred = logits.argmax(axis=1).reshape(gx.shape)
        ax.contourf(gx, gy, pred, levels=np.arange(-0.5, 3.5), cmap=CLASS_MAP, alpha=0.3)
        for label, color in enumerate(CLASS_COLORS):
            keep = y == label
            ax.scatter(X[keep, 0], X[keep, 1], s=12, c=color,
                       edgecolors="white", linewidths=0.2)
        ax.set(title=f"Saved state, epoch {epoch}", xlabel="Petal length (cm)",
               ylabel="Petal width (cm)")
    ax = axes[4]
    ax.plot(history["epoch"], history["train_accuracy"], label="Training accuracy")
    ax.plot(history["epoch"], history["val_accuracy"], label="Validation accuracy")
    ax.set(xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1.05),
           title="Recorded accuracy history")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

