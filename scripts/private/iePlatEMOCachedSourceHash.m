function digest = iePlatEMOCachedSourceHash(digest, archive)
% Exact revisions that preserve the benchmark and solver results.
    if nargin < 2, archive = false; end
    % The optional study trace leaves the ordinary v2.2 trajectory unchanged.
    switch digest
        case {"e2a94737699db4c400eedd82a30603502fa2e5d1fbe398a8beaf74fc21b0250c", ...
              "c4f868b34b7a320dccedb1342f24091ac94b6b1ac6d272d33e24e550485fb10e"}
            digest = "1c601aa07a13b9a262eb6de0b3b6e67bbfa58d789023066bba483a2209681661";
        case {"3c94656c1ffbe9a24072303e739884e4c273c6db22ae1c3b2c3918ef6ff82a18", ...
              "a3aec78080388d17e984a8d19b9a88714ab3ffbc82c706ee397c70b56a9f52dc"}
            digest = "de4bad8f6856061b0693bbadc7ac3dc7c7115514803f8c3a31dc70d0aa7ff346";
    end
    if archive, return; end
    switch digest
        % v2.2 uses raw digests. These aliases preserve the earlier task ids.
        case {"529b8bea22f9017898870155616e01a24d65ede65a49da00430fb4bafe68b330", ...
              "3f5c480d1101cb93e69f68ded4d4245e449e26d13bfbf91a607151081b2dc79b", ...
              "de4bad8f6856061b0693bbadc7ac3dc7c7115514803f8c3a31dc70d0aa7ff346", ...
              "67df6286fb24f74a776a8ea4ffab3fdff8a8e068630a489300952b997c00481c"}
            digest = "fb556eb1ccb5cc967d34249c6abaa11143932eafd39c27c89197719892189f0f";
        case {"4470463d9645a6a0c18942b93c675911a27f062496c5a2a8d8f84306dc2ca34b", ...
              "1c601aa07a13b9a262eb6de0b3b6e67bbfa58d789023066bba483a2209681661", ...
              "70426e75a9af0ecfe6bb6e83396c12d23b0adbbbfa79295211e0790b1596c0eb"}
            digest = "e069138d803f9aceb739545fbdffb001ee2dcf76bb257a791860cdeebbffed74";
        case {"1e6add7ea87db6b8501f559ded3cfb4e9547609efa8fe96219106188652d1759", ...
              "32c607cc3ae54bbab40cff467266f7f14aceac3e9fbfea34ae833298f871eb44", ...
              "ca7706bf4071b8132831cc837d0c27d1f54ba5a229fccc5c02713bffd73e1a2b"}
            digest = "1bfc5efa2e232220ddca0fa16903a4681792416ff5821d0a2b2a3d49e6583b5d";
        case "a38d858a2181dbe26576b36ed2fe3d2392170e8fda395e60f47b346a60f51c3d"
            digest = "c0916ff02f9c9a07588c1632c80e60388427216cad4da34c69308ede5f210fe6";
        case "622b030beede1412aeac2019556ef933b99955a01bc071cf4493ceaccdd58495"
            digest = "b1b0e5d347ad6a685f5f30d00998a906f51255afdeb4e3f47efe6184f98e14b4";
        case "5b2b2777f8379ecbe018e4d62a3a9eb958e8caea4d70aefd9b1e4501827883a9"
            digest = "0dac2b542691e51424fd861da819890ec08913d445b9d088608b3b61153877c0";
    end
end
