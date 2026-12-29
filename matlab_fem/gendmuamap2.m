function contrast = gendmuamap2(GLXY, CONTRAST, Rc, Oc, Otheta, Contrast4FibroGlandular)
%GENDMUAMAP Generate diffusion and absorption coefficients map.
%       GLXY        Global coordinate of the node in the mesh
%       Rc          Inclusion radius
%       Oc          Distance from the origin to the center of inclusion
%       Otheta      Angle between x-axis and the line connected from the
%                       origin to the center of inclusion

% Initialize the arrays.
contrast = ones(size(GLXY,1), 1);

%% Convert image to binary image

[x,map] = imread('breast.jpg');
% gray_fg = rgb2gray(x);
BW = im2bw(x,map,0.9);

% figure;
% subplot(1,2,1);
% imshow(gray_fg);
% subplot(1,2,2);
% imshow(BW);

%% PIXEL and the physical dimension used in FEM mesh

% number of pixels
pixel_length=length(BW(1,:));

% the physical dimension used in FEM mesh
m = min(GLXY(:,1));
M = max(GLXY(:,1));

[X,Y] = meshgrid( m : (M-m)/(pixel_length-1) : M );
Y = flipud(Y);

% label each node by its grayscale in the image
zi = griddata(X(:),Y(:),double(BW(:)),GLXY(:,1),GLXY(:,2));
 
 
%% Set background contrast for fibro-glandular and adipose

for i = 1:length(zi)
    if zi(i) > 0
        contrast(i,1) = Contrast4FibroGlandular; % fibro-glandular
    else
        contrast(i,1) = 1; % adipose
    end
end

%%

for n = 1:length(CONTRAST)
    % Shift (affine transform).
    DELTAx = Oc(n)*cos(Otheta(n));
    DELTAy = Oc(n)*sin(Otheta(n));
    T = [1 0 0; 0 1 0; -DELTAx -DELTAy 1];

    SHIFTxy = [GLXY(:,1) GLXY(:,2) ones(size(GLXY,1),1)] * T;
    [SHIFTtheta, SHIFTrho] = cart2pol(SHIFTxy(:,1), SHIFTxy(:,2));

    % Set the contrast in the specified domain.
    flag = SHIFTrho <= Rc(n);
    contrast(flag) = CONTRAST(n);
end

% % Show the result.
% tri = delaunay(GLXY(:,1), GLXY(:,2));
% figure, trisurf(tri, GLXY(:,1), GLXY(:,2), contrast);
% colormap('jet'); shading interp; axis equal; view(0, 89.9);
% figure, triplot(tri, GLXY(:,1), GLXY(:,2), 'o-b'); axis equal; grid on;
% hold on; plot(GLXY(flag,1), GLXY(flag,2), '*r', 'markersize', 18);
