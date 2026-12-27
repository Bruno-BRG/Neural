"""Modelos sem camadas de verdade: SVM, vizinhos, regressões, árvores, grupos e funções."""

import copy
import json
import pickle

import numpy as np
import pytest

pytest.importorskip("sklearn")
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import load_diabetes, load_digits, load_iris, make_moons
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier

import neural
from neural.classic_layers import Reader

from tests.helpers import last, start, web_of  # noqa: F401

X, Y = load_iris(return_X_y=True)
A, B = load_diabetes(return_X_y=True)
M, N = make_moons(120, noise=.2, random_state=0)


def panel(w):
    return last(w)[1]["@map"]


@pytest.mark.parametrize("model, x, y", [
    (SVC(), X, Y), (SVC(kernel="linear"), M, N), (SVR(), A, B), (KNeighborsClassifier(), X, Y),
    (KNeighborsRegressor(), A, B), (LinearRegression(), A, B), (Ridge(), A, B),
    (LogisticRegression(max_iter=500), X, Y), (GaussianNB(), X, Y), (DecisionTreeClassifier(), X, Y),
    (RandomForestClassifier(10, random_state=0), X, Y),
    (make_pipeline(StandardScaler(), SVC()), X, Y), (GridSearchCV(SVC(), {"C": [1, 2]}), X, Y),
], ids=lambda v: type(v).__name__ if hasattr(v, "fit") else "")
def test_the_model_shows_its_parts_and_keeps_its_answers(start, model, x, y):
    clean = copy.deepcopy(model).fit(x, y).predict(x)
    w = start(model, data=(x[::3], y[::3]))
    model.fit(x, y)
    frame, details, _ = last(w)
    assert frame["classic"] and details["@map"]["score"]["notes"]
    columns, links = web_of(w)
    assert len(columns) >= 2 and links and "output" in {n for c in columns.values() for n in c["nodes"]}
    np.testing.assert_allclose(model.predict(x), clean)


def test_support_vectors_explain_the_decision(start):
    model = SVC()
    w = start(model)
    model.fit(M, N)
    columns, _ = web_of(w)
    vectors = next(c for c in columns.values() if c.get("unit") == "vetor de suporte")
    assert vectors["whole"] == len(model.support_)
    m = panel(w)["map"]
    assert m["names"] == ["0", "1"] and len(m["cells"]) == m["grid"][0] * m["grid"][1]
    assert len(m["ring"]) > 0


def test_the_neighbours_that_vote_are_on_the_map(start):
    model = KNeighborsClassifier(5)
    w = start(model, data=(M, N))
    model.fit(M, N)
    w._infer({"index": 3})
    data = panel(w)
    assert len(data["near"]) == 5 and len(data["sample"]) == 2


def test_the_reason_names_the_class_that_the_model_chose(start):
    model = LogisticRegression()
    w = start(model, labels=["não", "sim"], inputs=["a", "b"])
    model.fit(M, N)
    for row in M[N == 0][:3]:
        said = ["não", "sim"][model.predict(row[None])[0]]
        assert panel(w)["why"]["target"] == said


def test_one_input_gives_a_curve(start):
    model = LinearRegression()
    w = start(model)
    model.fit(A[:, 2:3], B)
    curve = panel(w)["curve"]
    assert np.allclose(curve["y"], model.predict(np.array(curve["x"])[:, None]), rtol=1e-3)


def test_learning_curve_and_rounds(start):
    w = start(LogisticRegression(max_iter=500), data=(X[::2], Y[::2]))
    w.learn(X, Y, parts=4)
    assert w.store.step == 4
    model = GradientBoostingRegressor(n_estimators=12)
    w = start(model, data=(A[:50], B[:50]))
    model.fit(A, B)
    assert w.store.step == 12
    assert w.store.progress["unit"] == "Rodada"


@pytest.mark.parametrize("model", [KMeans(3, n_init=1), DBSCAN(), IsolationForest(n_estimators=10)],
                         ids=lambda m: type(m).__name__)
def test_models_without_a_right_answer(start, model):
    w = start(model)
    model.fit(X)
    assert panel(w)["map"]["points"]["x"]


def test_text_in_text_out(start):
    model = make_pipeline(TfidfVectorizer(), LogisticRegression())
    texts, tags = ["muito bom", "gostei", "ruim", "odiei"] * 4, ["pos", "pos", "neg", "neg"] * 4
    w = start(model, data=(texts, tags))
    model.fit(texts, tags)
    w._infer({"text": "gostei muito"})
    frame, details, _ = last(w)
    assert frame["prediction"][0][0] == "pos"
    assert {name for name, *_ in details["@map"]["why"]["list"]} == {"gostei", "muito"}


def test_a_drawing_goes_to_the_model(start):
    digits = load_digits()
    model = SVC()
    w = start(model)
    w.playground(image_shape=(8, 8), samples=list(zip(digits.data / 16, digits.target)))
    model.fit(digits.data / 16, digits.target)
    assert w.store.playground["image"] == [1, 8, 8]
    w._infer({"pixels": (digits.images[3] / 16).tolist()})
    frame = last(w)[0]
    assert frame["origin"] == "playground" and frame["nodes"]["input"]["shape"] == [1, 64]


def test_any_function_is_a_model(start):
    def rule(x):
        return x[:, 0] * 2 + x[:, 1]
    w = start(rule)
    w.show(M)
    columns, _ = web_of(w)
    assert len(columns) >= 2


def test_a_watched_model_saves_clean(start):
    model = SVC()
    start(model)
    model.fit(M, N)
    again = pickle.loads(pickle.dumps(model))
    assert "fit" not in vars(again)
    np.testing.assert_array_equal(again.predict(M), model.predict(M))


def test_the_studio_repeats_a_classic_training():
    from neural.center import Studio

    def train(p, watch):
        watch(SVC(C=p.C), data=(X[::2], Y[::2])).model.fit(X, Y)
    studio = Studio(train, {"C": neural.param(1.0, .1, 10)}, port=0, open_browser=False)
    try:
        studio._round({"C": 2.0})
        assert studio.store.rounds[-1]["state"] == "finished", studio.store.error
        assert studio.store.rounds[-1]["results"]
        assert any("@map" in d for _, d, _ in studio.store.frames.values())
    finally:
        studio._drop()
        studio.server.shutdown()


@pytest.mark.parametrize("name", ["xgboost", "lightgbm", "catboost"])
def test_boosting_libraries_show_each_round(start, name):
    lib = pytest.importorskip(name)
    model = {"xgboost": lambda: lib.XGBClassifier(n_estimators=8),
             "lightgbm": lambda: lib.LGBMClassifier(n_estimators=8, verbose=-1),
             "catboost": lambda: lib.CatBoostClassifier(iterations=8, verbose=False,
                                                        allow_writing_files=False)}[name]()
    w = start(model, data=(X[::3], Y[::3]))
    model.fit(X, Y)
    assert w.store.step == 8
    json.dumps(panel(w))


def people():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    job = rng.choice(["médico", "ator", "piloto"], 400)
    age = rng.integers(18, 80, 400).astype(float)
    y = ((age > 40) & (job != "ator")).astype(int)
    age[::9] = np.nan
    x = pd.DataFrame({"idade": age, "emprego": pd.Categorical(job), "horas": rng.integers(10, 60, 400)})
    x.loc[::7, "emprego"] = np.nan
    return x, y


def test_xgboost_with_categories_and_empty_values(start):
    xgboost = pytest.importorskip("xgboost")
    x, y = people()
    model = xgboost.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=.3, enable_categorical=True,
                                  early_stopping_rounds=5, eval_metric="logloss")
    w = start(model, data=(x[300:], y[300:]))
    model.fit(x[:200], y[:200], eval_set=[(x[:200], y[:200]), (x[200:300], y[200:300])], verbose=False)
    names = {m[2] for m in w.store.metrics}
    assert "logloss validação" in names and "logloss teste" not in names

    # as árvores somam a resposta, só com as rodadas que a previsão usa
    layers = {a.id: a for a in Reader(model, x[:20], None, None).layers}
    trees, total = layers["modelo.arvores"], layers["modelo.decisao"]
    assert trees.total == model.best_iteration + 1 < model.get_booster().num_boosted_rounds()
    margin = model.predict(x[:1], output_margin=True)[0]
    assert total.out[0, 0] == pytest.approx(margin, abs=1e-4)
    bare = [model.predict(x[:20], output_margin=True, iteration_range=(0, k)) for k in (1, 2)]
    assert trees.out[:, 1] == pytest.approx(bare[1] - bare[0], abs=1e-4)

    w._infer({"index": 5})  # a linha 305 tem um valor de cada tipo
    p = panel(w)
    assert {"map", "importance", "score"} <= set(p) and p["map"]["fixed"]
    assert p["importance"][0][0] in ("idade", "emprego")
    why = {name: value for name, value, _ in p["why"]["list"]}
    assert isinstance(why.get("emprego", ""), str)
    for i in range(12):  # inclui linhas com valores vazios
        w._infer({"index": i})
        json.dumps(last(w), allow_nan=False)
    w._infer({"text": json.dumps({"idade": None, "emprego": "ator", "horas": 30})})
    assert last(w)[0]["prediction"][0][0] == "0"
    empty = next(i for i in range(12) if x["emprego"].isna().iloc[300 + i])
    text = w._infer({"index": empty, "export": "text"})["text"]
    assert json.loads(text)["emprego"] is None
    w._infer({"text": text})
    w._infer({"text": json.dumps({"idade": 50, "emprego": None, "horas": None})})  # um inteiro vazio
    with pytest.raises(ValueError, match="emprego: use uma destas opções"):
        w._infer({"text": json.dumps({"idade": 50, "emprego": "medico", "horas": 30})})


def test_xgboost_trees_with_many_classes(start):
    xgboost = pytest.importorskip("xgboost")
    x = X.copy()
    x[::5, 0] = np.nan
    y = np.arange(len(x)) % 3
    model = xgboost.XGBClassifier(n_estimators=6, max_depth=2)
    w = start(model, data=(x, y))
    model.fit(x, y)
    trees = {a.id: a for a in Reader(model, x, None, None).layers}["modelo.arvores"]
    assert trees.out.shape[1] == 6
    assert "map" in panel(w)
    regression = xgboost.XGBRegressor(n_estimators=6).fit(x, y * 1.5)
    assert "modelo.arvores" in {a.id for a in Reader(regression, x, None, None).layers}
