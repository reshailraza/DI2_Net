function base = gendmuamap(GLXY, CONTRAST, Rc, Oc, Otheta)
%GENDMUAMAP Generate diffusion and absorption coefficients map.
%       GLXY        Global coordinate of the node in the mesh
%       Rc          Inclusion radius
%       Oc          Distance from the origin to the center of inclusion
%       Otheta      Angle between x-axis and the line connected from the
%                       origin to the center of inclusion

% Initialize the arrays.
base = ones(size(GLXY,1), 1);

for n = 1:length(CONTRAST)
    % Shift (affine transform).
    DELTAx = Oc(n)*cos(Otheta(n));
    DELTAy = Oc(n)*sin(Otheta(n));
    T = [1 0 0; 0 1 0; -DELTAx -DELTAy 1];

    SHIFTxy = [GLXY(:,1) GLXY(:,2) ones(size(GLXY,1),1)] * T;
    [SHIFTtheta, SHIFTrho] = cart2pol(SHIFTxy(:,1), SHIFTxy(:,2));

    % Set the contrast in the specified domain.
    flag = SHIFTrho <= Rc(n);
    base(flag) = CONTRAST(n);
end

% % Show the result.
% tri = delaunay(GLXY(:,1), GLXY(:,2));
% figure, trisurf(tri, GLXY(:,1), GLXY(:,2), base); colorbar;
% colormap('hot'); shading interp; axis equal; view(0, 89); axis equal off; grid off;
% figure, triplot(tri, GLXY(:,1), GLXY(:,2), 'o-b'); axis equal; grid on;
% hold on; plot(GLXY(flag,1), GLXY(flag,2), '*r', 'markersize', 18);


