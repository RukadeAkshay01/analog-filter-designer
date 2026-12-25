# Analog Filter Designer

Design low-pass, high-pass, band-pass, and band-stop analog filters in Streamlit using Butterworth, Chebyshev I, or Bessel approximations.

Choose a prototype order from 1 to 10 and enter the cutoff frequencies in Hz, or enter passband and stopband edges and attenuation limits in dB to find the minimum order that meets them.

Set the source resistance to generate an ideal LC ladder and its load resistance. The magnitude plot compares the circuit response with the transfer function. You can also inspect the phase, poles, and zeros, view the circuit diagram, and download component values as a CSV.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Run `python test_filters.py` to check the filter designs against SciPy, compare ladder and transfer-function responses, and verify order selection.