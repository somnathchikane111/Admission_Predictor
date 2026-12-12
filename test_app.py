import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from streamlit.testing.v1 import AppTest

def test_app_runs_and_predicts():
    at = AppTest.from_file(str(pathlib.Path(__file__).resolve().parents[1] / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    at.selectbox[0].select("LOBC"); at.number_input[0].set_value(88.5); at.run()
    assert not at.exception, at.exception
    assert len(at.dataframe) >= 1
    print("metrics:", [m.value for m in at.metric][:5])

if __name__ == "__main__":
    test_app_runs_and_predicts(); print("APP OK")
