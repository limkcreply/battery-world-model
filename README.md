# Battery World Model

A test script to demonstrate a trained world model predicting battery degradation states.

<!-- Runs the released trained weights in weights/lfp.pt.gz for inference on the sample or your own data. -->

## Install

```
pip install -r requirements.txt
```

## Run

```
python predict.py
```

Reads `sample/cell.csv`. Replace that file with your own to run on your data.

## Output

- `result.csv`: state of health per cycle
- `result.png`: chart

## License

PolyForm Noncommercial 1.0.0, see `LICENSE`.
