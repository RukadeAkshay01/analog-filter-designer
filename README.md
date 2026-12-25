# Analog Filter Designer (SP01)

Web app that designs analog filters and suggests RLC component values.

- Types: low-pass, high-pass, band-pass, band-stop
- Approximations: Butterworth, Chebyshev I, Bessel
- Input: order and cutoff, or passband/stopband specs (the app finds the minimum order)
- Output: Bode magnitude and phase, pole-zero plot, LC ladder values (CSV download)

## Run

    pip install -r requirements.txt
    streamlit run app.py

## Test

    python test_filters.py

## Files

- `app.py`: user interface (Streamlit)
- `filters.py`: filter design, order calculation and ladder values
- `test_filters.py`: checks against SciPy, and the ladder circuit against the transfer function
