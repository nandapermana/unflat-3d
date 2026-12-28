# Author: nandapermana
class Unflat3d < Formula
  include Language::Python::Virtualenv

  desc "Turn one anime picture into a rigged 3D webcam avatar"
  homepage "https://github.com/nandapermana/unflat-3d"
  head "https://github.com/nandapermana/unflat-3d.git", branch: "main"

  depends_on "numpy"
  depends_on "pillow"
  depends_on "python@3.14"
  depends_on "uv"

  def install
    virtualenv_create(libexec, "python3.14").pip_install_and_link buildpath
  end

  def caveats
    <<~EOS
      Making avatars needs Linux or WSL2 with an NVIDIA GPU (12 GB or more).
      Install ComfyUI, SkinTokens and the models with:
        unflat-3d setup
    EOS
  end

  test do
    assert_match "create", shell_output("#{bin}/unflat-3d --help")
  end
end
