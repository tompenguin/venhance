class Venhance < Formula
  include Language::Python::Virtualenv

  desc "AI video enhancer with frame interpolation and super-resolution"
  homepage "https://github.com/tompenguin/venhance"
  url "https://github.com/tompenguin/venhance.git",
      tag:      "v0.1.0",
      revision: "200f2ee53a2479f2e15ae55911edbc3f3e6342f1"
  license all_of: ["MIT", "Apache-2.0"]

  depends_on arch: :arm64
  depends_on "ffmpeg"
  depends_on :macos
  depends_on "numpy"
  depends_on "pydantic" => :no_linkage
  depends_on "python@3.15"
  depends_on "pytorch"

  pypi_packages package_name:     "",
                extra_packages:   %w[rich typer],
                exclude_packages: "pydantic"

  resource "annotated-doc" do
    url "https://files.pythonhosted.org/packages/0b/7d/bdbf3062e5dae31da8b3de1e3269110beb93d268df4a7f6d22b167c6cee0/annotated_doc-0.0.7.tar.gz"
    sha256 "0a30ef8f5322a4173720ae6712dc9a5e58f5a19868f3f167b4b5778db066c2b5"
  end

  resource "markdown-it-py" do
    url "https://files.pythonhosted.org/packages/d6/42/7307c420a8571c10f5a10ecc9f5cccbb433093f4ba69e03f32efb09e05e6/markdown_it_py-4.4.0.tar.gz"
    sha256 "fd3818d620986c906b06e15cd8d2013a55fe58c948ce1fe6f2ebf926145a0503"
  end

  resource "mdurl" do
    url "https://files.pythonhosted.org/packages/d6/54/cfe61301667036ec958cb99bd3efefba235e65cdeb9c84d24a8293ba1d90/mdurl-0.1.2.tar.gz"
    sha256 "bb413d29f5eea38f31dd4754dd7377d4465116fb207585f97bf925588687c1ba"
  end

  resource "pygments" do
    url "https://files.pythonhosted.org/packages/79/ed/5d12f19e8ad5e6a2ba0e1e10cdb1de6ee77a266065dc893645412aeb82bc/pygments-2.21.1.tar.gz"
    sha256 "53c6f74de0141a082ac434e208b3f467b4698804b75b40e5e1570f331b04243d"
  end

  resource "rich" do
    url "https://files.pythonhosted.org/packages/c0/8f/0722ca900cc807c13a6a0c696dacf35430f72e0ec571c4275d2371fca3e9/rich-15.0.0.tar.gz"
    sha256 "edd07a4824c6b40189fb7ac9bc4c52536e9780fbbfbddf6f1e2502c31b068c36"
  end

  resource "shellingham" do
    url "https://files.pythonhosted.org/packages/58/15/8b3609fd3830ef7b27b655beb4b4e9c62313a4e8da8c676e142cc210d58e/shellingham-1.5.4.tar.gz"
    sha256 "8dbca0739d487e5bd35ab3ca4b36e11c4078f3a234bfce294b0a0291363404de"
  end

  resource "typer" do
    url "https://files.pythonhosted.org/packages/f3/2c/11da05a5406c622bf10b220824d1ed1ab7bb71c354d7db32ecdd30629d61/typer-0.31.1.tar.gz"
    sha256 "522f4f38e1ce9cc6a64a0b101e8cba74f24b474c31d9c499fcd5949ace805685"
  end

  allow_network_access! :build

  def install
    venv = virtualenv_install_with_resources

    site_packages = Language::Python.site_packages(venv.root/"bin/python3")
    pth_contents = "import site; site.addsitedir('#{formula_opt_libexec("pytorch")}/#{site_packages}')\n"
    (venv.site_packages/"homebrew-pytorch.pth").write pth_contents
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/venhance --version")

    system formula_opt_bin("ffmpeg")/"ffmpeg", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=30:duration=1", "in.mp4"
    output = shell_output("#{bin}/venhance probe in.mp4")
    assert_match "64x48", output
    assert_match "30.000", output

    system libexec/"bin/python", "-c", "import torch, venhance.pipeline"
  end
end
