function y = awgn(sig, snr, varargin)
% Minimal replacement for Communications Toolbox awgn(sig,snr,'measured').
% White Gaussian noise at the given SNR (dB) relative to the measured signal
% power over the whole array. Real input -> real noise, complex -> complex.
if isinf(snr) && snr > 0
    y = sig; return;
end
sigpower = sum(abs(sig(:)).^2)/numel(sig);
npow = sigpower/10^(snr/10);
if isreal(sig)
    y = sig + sqrt(npow)*randn(size(sig));
else
    y = sig + sqrt(npow/2)*(randn(size(sig)) + 1i*randn(size(sig)));
end
end
