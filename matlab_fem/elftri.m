function ELF = elftri(NPE, NIP, IPD, ELXY, ELD, ELMUA, S0, W0, RS, THETA)
%ELFTRI
%   ELFTRI called in MAIN to coumpute element matrices based on linear
%   and quadratic triangular elements and isoparamettic formulation.

% Call function QUADRTRI to compute arrays of integration points and
% weights for the given NIP and IPD.
[AL1, AL2, AL3, ALWT] = quadrtri(NIP, IPD);
T1 = [ cos(pi-THETA)  sin(pi-THETA) 0; % Rotate (affine transform).
      -sin(pi-THETA)  cos(pi-THETA) 0;
            0             0         1];
T2 = [      1             0         0; % Shift (affine transform).
            0             1         0;
      -RS*cos(THETA) -RS*sin(THETA) 1];
T = T2 * T1;

% Initialize the arrays.
m = size(ELXY,3);
ELF = zeros(NPE, m);
[SF, ~, ~, DET] = shapetri(NPE, AL1, AL2, AL3, ELXY);
CNST = 0.5 .* DET .* repmat(ALWT,[1 m]);

% For-loop on the numerical integration.
for ii = 1:m
    for NI = 1:NIP
%         AC1 = AL1(NI);
%         AC2 = AL2(NI);
%         AC3 = AL3(NI);
%         [SF, ~, ~, DET] = shapetri(NPE, AC1, AC2, AC3, ELXY);
%         CNST = 0.5 .* DET .* repmat(ALWT,[1 m]);
        SF_ = SF(:,NI);
        CNST_ = CNST(NI,ii);

        X = ELXY(:,1,ii).' * SF_;
        Y = ELXY(:,2,ii).' * SF_;
        D = ELD(:,ii).' * SF_;
        MUA = ELMUA(:,ii).' * SF_;

        % Distributed source.
        MUSP = 1/(3*D);
        MUTP = MUSP + MUA;
        SXY = [X Y 1] * T;
        SOURCE = S0 * MUSP/(4*pi) * exp(-SXY(2)^2/W0^2) * exp(-MUTP*abs(SXY(1)));

        ELF(:,ii) = ELF(:,ii) + ( -SOURCE * SF_ * CNST_ );
    end
end