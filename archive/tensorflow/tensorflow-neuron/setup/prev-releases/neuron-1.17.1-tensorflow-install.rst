.. _install-neuron-1.17.1-tensorflow:

.. meta::
   :noindex:
   :nofollow:
   :description: This content is archived and no longer maintained.
   :date-modified: 2026-03-11

Install TensorFlow Neuron
=========================

.. warning::

   This document is archived. TensorFlow is no longer officially supported
   by the AWS Neuron SDK. It is provided for reference only. For current
   framework support, see :doc:`/archive/frameworks/index`.



.. include:: /setup/install-templates/inf1/note-setup-cntr.rst

.. contents:: Table of contents
   :local:
   :depth: 2



Develop on AWS ML accelerator instance
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. include:: /setup/install-templates/inf1/develop_mode.rst



.. tab-set::

   .. tab-item:: TensorFlow 2.5.2

      .. tab-set::

         .. tab-item:: Ubuntu AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               . /etc/os-release
               sudo install -m 0755 -d /etc/apt/keyrings
               wget -qO - https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB | sudo gpg --batch --yes --dearmor -o /etc/apt/keyrings/neuron.gpg
               sudo tee /etc/apt/sources.list.d/neuron.list > /dev/null <<EOF
               deb [signed-by=/etc/apt/keyrings/neuron.gpg] https://apt.repos.neuron.amazonaws.com ${VERSION_CODENAME} main
               EOF

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-tools=2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.5.2.2.1.13.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.5.3.2.1.13.0 -y

         .. tab-item:: Amazon Linux AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               sudo tee /etc/yum.repos.d/neuron.repo > /dev/null <<EOF
               [neuron]
               name=Neuron YUM Repository
               baseurl=https://yum.repos.neuron.amazonaws.com
               enabled=1
               metadata_expire=0
               EOF
               sudo rpm --import https://yum.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-tools-2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.5.2.2.1.13.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install tensorflow-model-server-neuron-2.5.3.2.1.13.0 -y

         .. tab-item:: Ubuntu DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 --allow-change-held-packages -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-tools=2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.5.2.2.1.13.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.5.3.2.1.13.0 --allow-change-held-packages -y

         .. tab-item:: Amazon Linux DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete aws-neuron-dkms
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-tools-2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.5.2.2.1.13.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete tensorflow-model-server-neuron
               sudo dnf install tensorflow-model-server-neuron-2.5.3.2.1.13.0 -y



 
   .. tab-item:: TensorFlow 2.4.3

      .. tab-set::

         .. tab-item:: Ubuntu AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               . /etc/os-release
               sudo install -m 0755 -d /etc/apt/keyrings
               wget -qO - https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB | sudo gpg --batch --yes --dearmor -o /etc/apt/keyrings/neuron.gpg
               sudo tee /etc/apt/sources.list.d/neuron.list > /dev/null <<EOF
               deb [signed-by=/etc/apt/keyrings/neuron.gpg] https://apt.repos.neuron.amazonaws.com ${VERSION_CODENAME} main
               EOF

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-tools=2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.4.3.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.4.3.2.1.14.0 -y

         .. tab-item:: Amazon Linux AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               sudo tee /etc/yum.repos.d/neuron.repo > /dev/null <<EOF
               [neuron]
               name=Neuron YUM Repository
               baseurl=https://yum.repos.neuron.amazonaws.com
               enabled=1
               metadata_expire=0
               EOF
               sudo rpm --import https://yum.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-tools-2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.4.3.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install tensorflow-model-server-neuron-2.4.3.2.1.14.0 -y

         .. tab-item:: Ubuntu DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 --allow-change-held-packages -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-tools=2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.4.3.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.4.3.2.1.14.0 --allow-change-held-packages -y

         .. tab-item:: Amazon Linux DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete aws-neuron-dkms
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-tools-2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.4.3.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete tensorflow-model-server-neuron
               sudo dnf install tensorflow-model-server-neuron-2.4.3.2.1.14.0 -y


   .. tab-item:: TensorFlow 2.3.4

      .. tab-set::

         .. tab-item:: Ubuntu AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               . /etc/os-release
               sudo install -m 0755 -d /etc/apt/keyrings
               wget -qO - https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB | sudo gpg --batch --yes --dearmor -o /etc/apt/keyrings/neuron.gpg
               sudo tee /etc/apt/sources.list.d/neuron.list > /dev/null <<EOF
               deb [signed-by=/etc/apt/keyrings/neuron.gpg] https://apt.repos.neuron.amazonaws.com ${VERSION_CODENAME} main
               EOF

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-tools=2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.3.4.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.3.4.2.1.14.0 -y

         .. tab-item:: Amazon Linux AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               sudo tee /etc/yum.repos.d/neuron.repo > /dev/null <<EOF
               [neuron]
               name=Neuron YUM Repository
               baseurl=https://yum.repos.neuron.amazonaws.com
               enabled=1
               metadata_expire=0
               EOF
               sudo rpm --import https://yum.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-tools-2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.3.4.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install tensorflow-model-server-neuron-2.3.4.2.1.14.0 -y

         .. tab-item:: Ubuntu DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 --allow-change-held-packages -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-tools=2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.3.4.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.3.4.2.1.14.0 --allow-change-held-packages -y

         .. tab-item:: Amazon Linux DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete aws-neuron-dkms
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-tools-2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.3.4.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete tensorflow-model-server-neuron
               sudo dnf install tensorflow-model-server-neuron-2.3.4.2.1.14.0 -y


   .. tab-item:: TensorFlow 2.2.3

      .. tab-set::

         .. tab-item:: Ubuntu AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               . /etc/os-release
               sudo install -m 0755 -d /etc/apt/keyrings
               wget -qO - https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB | sudo gpg --batch --yes --dearmor -o /etc/apt/keyrings/neuron.gpg
               sudo tee /etc/apt/sources.list.d/neuron.list > /dev/null <<EOF
               deb [signed-by=/etc/apt/keyrings/neuron.gpg] https://apt.repos.neuron.amazonaws.com ${VERSION_CODENAME} main
               EOF

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-tools=2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.2.3.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.2.3.2.1.14.0 -y

         .. tab-item:: Amazon Linux AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               sudo tee /etc/yum.repos.d/neuron.repo > /dev/null <<EOF
               [neuron]
               name=Neuron YUM Repository
               baseurl=https://yum.repos.neuron.amazonaws.com
               enabled=1
               metadata_expire=0
               EOF
               sudo rpm --import https://yum.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-tools-2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.2.3.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install tensorflow-model-server-neuron-2.2.3.2.1.14.0 -y

         .. tab-item:: Ubuntu DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 --allow-change-held-packages -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-tools=2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.2.3.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.2.3.2.1.14.0 --allow-change-held-packages -y

         .. tab-item:: Amazon Linux DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete aws-neuron-dkms
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-tools-2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.2.3.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete tensorflow-model-server-neuron
               sudo dnf install tensorflow-model-server-neuron-2.2.3.2.1.14.0 -y


   .. tab-item:: TensorFlow 2.1.4

      .. tab-set::

         .. tab-item:: Ubuntu AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               . /etc/os-release
               sudo install -m 0755 -d /etc/apt/keyrings
               wget -qO - https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB | sudo gpg --batch --yes --dearmor -o /etc/apt/keyrings/neuron.gpg
               sudo tee /etc/apt/sources.list.d/neuron.list > /dev/null <<EOF
               deb [signed-by=/etc/apt/keyrings/neuron.gpg] https://apt.repos.neuron.amazonaws.com ${VERSION_CODENAME} main
               EOF

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-tools=2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.1.4.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.1.4.2.1.14.0 -y

         .. tab-item:: Amazon Linux AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               sudo tee /etc/yum.repos.d/neuron.repo > /dev/null <<EOF
               [neuron]
               name=Neuron YUM Repository
               baseurl=https://yum.repos.neuron.amazonaws.com
               enabled=1
               metadata_expire=0
               EOF
               sudo rpm --import https://yum.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-tools-2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.1.4.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install tensorflow-model-server-neuron-2.1.4.2.1.14.0 -y

         .. tab-item:: Ubuntu DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 --allow-change-held-packages -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-tools=2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.1.4.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.1.4.2.1.14.0 --allow-change-held-packages -y

         .. tab-item:: Amazon Linux DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete aws-neuron-dkms
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-tools-2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.1.4.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete tensorflow-model-server-neuron
               sudo dnf install tensorflow-model-server-neuron-2.1.4.2.1.14.0 -y


   .. tab-item:: TensorFlow 1.15.5

      .. tab-set::

         .. tab-item:: Ubuntu AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               . /etc/os-release
               sudo install -m 0755 -d /etc/apt/keyrings
               wget -qO - https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB | sudo gpg --batch --yes --dearmor -o /etc/apt/keyrings/neuron.gpg
               sudo tee /etc/apt/sources.list.d/neuron.list > /dev/null <<EOF
               deb [signed-by=/etc/apt/keyrings/neuron.gpg] https://apt.repos.neuron.amazonaws.com ${VERSION_CODENAME} main
               EOF

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-tools=2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==1.15.5.2.1.14.0 neuron-cc==1.9.1.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=1.15.0.2.1.14.0 -y

         .. tab-item:: Amazon Linux AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               sudo tee /etc/yum.repos.d/neuron.repo > /dev/null <<EOF
               [neuron]
               name=Neuron YUM Repository
               baseurl=https://yum.repos.neuron.amazonaws.com
               enabled=1
               metadata_expire=0
               EOF
               sudo rpm --import https://yum.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-tools-2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Instal Jupyter notebook kernel
               pip install ipykernel
               python3.6 -m ipykernel install --user --name tensorflow_venv --display-name "Python (Neuron TensorFlow)"
               pip install jupyter notebook
               pip install environment_kernels


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==1.15.5.2.1.14.0 neuron-cc==1.9.1.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install tensorflow-model-server-neuron-1.15.0.2.1.14.0 -y

         .. tab-item:: Ubuntu DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 --allow-change-held-packages -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-tools=2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               # Activate TensorFlow
               source activate aws_neuron_tensorflow_p36

               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==1.15.5.2.1.14.0 neuron-cc==1.9.1.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=1.15.0.2.1.14.0 --allow-change-held-packages -y

         .. tab-item:: Amazon Linux DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete aws-neuron-dkms
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               # Install Neuron Tools
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-tools-2.0.623.0 -y

               # Install Neuron TensorBoard
               pip install tensorboard-plugin-neuron==2.2.0.0

               export PATH=/opt/aws/neuron/bin:$PATH

               # Activate TensorFlow
               source activate aws_neuron_tensorflow_p36

               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==1.15.5.2.1.14.0 neuron-cc==1.9.1.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete tensorflow-model-server-neuron
               sudo dnf install tensorflow-model-server-neuron-1.15.0.2.1.14.0 -y
         

Compile on compute instance
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. include:: /setup/install-templates/inf1/compile_mode.rst



.. tab-set::

   .. tab-item:: TensorFlow 2.5.2

      .. tab-set::

         .. tab-item:: Ubuntu AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.5.2.2.1.14.0 "protobuf"

         .. tab-item:: Amazon Linux AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.5.2.2.1.14.0 "protobuf"

         .. tab-item:: Ubuntu DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.5.2.2.1.14.0 "protobuf"

         .. tab-item:: Amazon Linux DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.5.2.2.1.14.0 "protobuf"





   .. tab-item:: TensorFlow 2.4.3

      .. tab-set::

         .. tab-item:: Ubuntu AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.4.3.2.1.14.0 "protobuf"

         .. tab-item:: Amazon Linux AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.4.3.2.1.14.0 "protobuf"

         .. tab-item:: Ubuntu DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.4.3.2.1.14.0 "protobuf"

         .. tab-item:: Amazon Linux DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.4.3.2.1.14.0 "protobuf"


   .. tab-item:: TensorFlow 2.3.4

      .. tab-set::

         .. tab-item:: Ubuntu AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.3.4.2.1.14.0 "protobuf"

         .. tab-item:: Amazon Linux AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.3.4.2.1.14.0 "protobuf"

         .. tab-item:: Ubuntu DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.3.4.2.1.14.0 "protobuf"

         .. tab-item:: Amazon Linux DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.3.4.2.1.14.0 "protobuf"


   .. tab-item:: TensorFlow 2.2.3

      .. tab-set::

         .. tab-item:: Ubuntu AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.2.3.2.1.14.0 "protobuf"

         .. tab-item:: Amazon Linux AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.2.3.2.1.14.0 "protobuf"

         .. tab-item:: Ubuntu DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.2.3.2.1.14.0 "protobuf"

         .. tab-item:: Amazon Linux DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.2.3.2.1.14.0 "protobuf"


   .. tab-item:: TensorFlow 2.1.4

      .. tab-set::

         .. tab-item:: Ubuntu AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.1.4.2.1.14.0 "protobuf"

         .. tab-item:: Amazon Linux AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.1.4.2.1.14.0 "protobuf"

         .. tab-item:: Ubuntu DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.1.4.2.1.14.0 "protobuf"

         .. tab-item:: Amazon Linux DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron[cc]==2.1.4.2.1.14.0 "protobuf"


   .. tab-item:: TensorFlow 1.15.5

      .. tab-set::

         .. tab-item:: Ubuntu AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==1.15.5.2.1.14.0 neuron-cc==1.9.1.0 "protobuf"

         .. tab-item:: Amazon Linux AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==1.15.5.2.1.14.0 neuron-cc==1.9.1.0 "protobuf"

         .. tab-item:: Ubuntu DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Activate TensorFlow
               source activate aws_neuron_tensorflow_p36

               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==1.15.5.2.1.14.0 neuron-cc==1.9.1.0 "protobuf"

         .. tab-item:: Amazon Linux DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Activate TensorFlow
               source activate aws_neuron_tensorflow_p36

               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==1.15.5.2.1.14.0 neuron-cc==1.9.1.0 "protobuf"






Deploy on AWS ML accelerator instance
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. include:: /setup/install-templates/inf1/deploy_mode.rst



.. tab-set::

   .. tab-item:: TensorFlow 2.5.2

      .. tab-set::

         .. tab-item:: Ubuntu AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               . /etc/os-release
               sudo install -m 0755 -d /etc/apt/keyrings
               wget -qO - https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB | sudo gpg --batch --yes --dearmor -o /etc/apt/keyrings/neuron.gpg
               sudo tee /etc/apt/sources.list.d/neuron.list > /dev/null <<EOF
               deb [signed-by=/etc/apt/keyrings/neuron.gpg] https://apt.repos.neuron.amazonaws.com ${VERSION_CODENAME} main
               EOF

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.5.2.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.5.3.2.1.14.0 -y

         .. tab-item:: Amazon Linux AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               sudo tee /etc/yum.repos.d/neuron.repo > /dev/null <<EOF
               [neuron]
               name=Neuron YUM Repository
               baseurl=https://yum.repos.neuron.amazonaws.com
               enabled=1
               metadata_expire=0
               EOF
               sudo rpm --import https://yum.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.5.2.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install tensorflow-model-server-neuron-2.5.3.2.1.14.0 -y

         .. tab-item:: Ubuntu DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 --allow-change-held-packages -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.5.2.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.5.3.2.1.14.0 --allow-change-held-packages -y

         .. tab-item:: Amazon Linux DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete aws-neuron-dkms
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.5.2.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete tensorflow-model-server-neuron
               sudo dnf install tensorflow-model-server-neuron-2.5.3.2.1.14.0 -y





   .. tab-item:: TensorFlow 2.4.3

      .. tab-set::

         .. tab-item:: Ubuntu AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               . /etc/os-release
               sudo install -m 0755 -d /etc/apt/keyrings
               wget -qO - https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB | sudo gpg --batch --yes --dearmor -o /etc/apt/keyrings/neuron.gpg
               sudo tee /etc/apt/sources.list.d/neuron.list > /dev/null <<EOF
               deb [signed-by=/etc/apt/keyrings/neuron.gpg] https://apt.repos.neuron.amazonaws.com ${VERSION_CODENAME} main
               EOF

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.4.3.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.4.3.2.1.14.0 -y

         .. tab-item:: Amazon Linux AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               sudo tee /etc/yum.repos.d/neuron.repo > /dev/null <<EOF
               [neuron]
               name=Neuron YUM Repository
               baseurl=https://yum.repos.neuron.amazonaws.com
               enabled=1
               metadata_expire=0
               EOF
               sudo rpm --import https://yum.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.4.3.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install tensorflow-model-server-neuron-2.4.3.2.1.14.0 -y

         .. tab-item:: Ubuntu DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 --allow-change-held-packages -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.4.3.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.4.3.2.1.14.0 --allow-change-held-packages -y

         .. tab-item:: Amazon Linux DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete aws-neuron-dkms
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.4.3.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete tensorflow-model-server-neuron
               sudo dnf install tensorflow-model-server-neuron-2.4.3.2.1.14.0 -y


   .. tab-item:: TensorFlow 2.3.4

      .. tab-set::

         .. tab-item:: Ubuntu AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               . /etc/os-release
               sudo install -m 0755 -d /etc/apt/keyrings
               wget -qO - https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB | sudo gpg --batch --yes --dearmor -o /etc/apt/keyrings/neuron.gpg
               sudo tee /etc/apt/sources.list.d/neuron.list > /dev/null <<EOF
               deb [signed-by=/etc/apt/keyrings/neuron.gpg] https://apt.repos.neuron.amazonaws.com ${VERSION_CODENAME} main
               EOF

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.3.4.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.3.4.2.1.14.0 -y

         .. tab-item:: Amazon Linux AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               sudo tee /etc/yum.repos.d/neuron.repo > /dev/null <<EOF
               [neuron]
               name=Neuron YUM Repository
               baseurl=https://yum.repos.neuron.amazonaws.com
               enabled=1
               metadata_expire=0
               EOF
               sudo rpm --import https://yum.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.3.4.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install tensorflow-model-server-neuron-2.3.4.2.1.14.0 -y

         .. tab-item:: Ubuntu DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 --allow-change-held-packages -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.3.4.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.3.4.2.1.14.0 --allow-change-held-packages -y

         .. tab-item:: Amazon Linux DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete aws-neuron-dkms
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.3.4.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete tensorflow-model-server-neuron
               sudo dnf install tensorflow-model-server-neuron-2.3.4.2.1.14.0 -y


   .. tab-item:: TensorFlow 2.2.3

      .. tab-set::

         .. tab-item:: Ubuntu AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               . /etc/os-release
               sudo install -m 0755 -d /etc/apt/keyrings
               wget -qO - https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB | sudo gpg --batch --yes --dearmor -o /etc/apt/keyrings/neuron.gpg
               sudo tee /etc/apt/sources.list.d/neuron.list > /dev/null <<EOF
               deb [signed-by=/etc/apt/keyrings/neuron.gpg] https://apt.repos.neuron.amazonaws.com ${VERSION_CODENAME} main
               EOF

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.2.3.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.2.3.2.1.14.0 -y

         .. tab-item:: Amazon Linux AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               sudo tee /etc/yum.repos.d/neuron.repo > /dev/null <<EOF
               [neuron]
               name=Neuron YUM Repository
               baseurl=https://yum.repos.neuron.amazonaws.com
               enabled=1
               metadata_expire=0
               EOF
               sudo rpm --import https://yum.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.2.3.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install tensorflow-model-server-neuron-2.2.3.2.1.14.0 -y

         .. tab-item:: Ubuntu DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 --allow-change-held-packages -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.2.3.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.2.3.2.1.14.0 --allow-change-held-packages -y

         .. tab-item:: Amazon Linux DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete aws-neuron-dkms
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.2.3.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete tensorflow-model-server-neuron
               sudo dnf install tensorflow-model-server-neuron-2.2.3.2.1.14.0 -y


   .. tab-item:: TensorFlow 2.1.4

      .. tab-set::

         .. tab-item:: Ubuntu AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               . /etc/os-release
               sudo install -m 0755 -d /etc/apt/keyrings
               wget -qO - https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB | sudo gpg --batch --yes --dearmor -o /etc/apt/keyrings/neuron.gpg
               sudo tee /etc/apt/sources.list.d/neuron.list > /dev/null <<EOF
               deb [signed-by=/etc/apt/keyrings/neuron.gpg] https://apt.repos.neuron.amazonaws.com ${VERSION_CODENAME} main
               EOF

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.1.4.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.1.4.2.1.14.0 -y

         .. tab-item:: Amazon Linux AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               sudo tee /etc/yum.repos.d/neuron.repo > /dev/null <<EOF
               [neuron]
               name=Neuron YUM Repository
               baseurl=https://yum.repos.neuron.amazonaws.com
               enabled=1
               metadata_expire=0
               EOF
               sudo rpm --import https://yum.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.1.4.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install tensorflow-model-server-neuron-2.1.4.2.1.14.0 -y

         .. tab-item:: Ubuntu DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 --allow-change-held-packages -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.1.4.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=2.1.4.2.1.14.0 --allow-change-held-packages -y

         .. tab-item:: Amazon Linux DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Note: There is no DLAMI Conda environment for this framework version
               #       Framework will be installed/updated inside a Python environment

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete aws-neuron-dkms
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==2.1.4.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete tensorflow-model-server-neuron
               sudo dnf install tensorflow-model-server-neuron-2.1.4.2.1.14.0 -y


   .. tab-item:: TensorFlow 1.15.5

      .. tab-set::

         .. tab-item:: Ubuntu AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               . /etc/os-release
               sudo install -m 0755 -d /etc/apt/keyrings
               wget -qO - https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB | sudo gpg --batch --yes --dearmor -o /etc/apt/keyrings/neuron.gpg
               sudo tee /etc/apt/sources.list.d/neuron.list > /dev/null <<EOF
               deb [signed-by=/etc/apt/keyrings/neuron.gpg] https://apt.repos.neuron.amazonaws.com ${VERSION_CODENAME} main
               EOF

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               ######################################################
               #   Only for Ubuntu 20 - Install Python3.6
               #
               # sudo add-apt-repository ppa:deadsnakes/ppa
               # sudo apt-get install python3.6
               #
               ######################################################
               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo apt-get install -y python3.6-venv g++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==1.15.5.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=1.15.0.2.1.14.0 -y

         .. tab-item:: Amazon Linux AMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Configure Linux for Neuron repository updates
               sudo tee /etc/yum.repos.d/neuron.repo > /dev/null <<EOF
               [neuron]
               name=Neuron YUM Repository
               baseurl=https://yum.repos.neuron.amazonaws.com
               enabled=1
               metadata_expire=0
               EOF
               sudo rpm --import https://yum.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               # Install Python venv and activate Python virtual environment to install
               # Neuron pip packages.
               sudo dnf install -y python3.6-venv gcc-c++
               python3.6 -m venv tensorflow_venv
               source tensorflow_venv/bin/activate
               pip install -U pip


               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==1.15.5.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf install tensorflow-model-server-neuron-1.15.0.2.1.14.0 -y

         .. tab-item:: Ubuntu DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Update OS packages
               sudo apt-get update -y

               # Install OS headers
               sudo apt-get install linux-headers-$(uname -r) -y

               # Install Neuron Driver
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install aws-neuron-dkms=2.2.13.0 --allow-change-held-packages -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               # Activate TensorFlow
               source activate aws_neuron_tensorflow_p36

               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==1.15.5.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version, please add '--allow-downgrades' option to 'sudo apt-get install'
               sudo apt-get install tensorflow-model-server-neuron=1.15.0.2.1.14.0 --allow-change-held-packages -y

         .. tab-item:: Amazon Linux DLAMI

            .. include :: /setup/install-templates/inf1/note-setup-general.rst

            .. code-block:: text

               # Update OS packages
               sudo dnf update -y

               # Install OS headers
               sudo dnf install -y "kernel-devel-uname-r = $(uname -r)"

               # Install Neuron Driver
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete aws-neuron-dkms
               sudo dnf install aws-neuron-dkms-2.2.13.0 -y

               ####################################################################################
               # Warning: If Linux kernel is updated as a result of OS package update
               #          Neuron driver (aws-neuron-dkms) should be re-installed after reboot
               ####################################################################################

               export PATH=/opt/aws/neuron/bin:$PATH

               # Activate TensorFlow
               source activate aws_neuron_tensorflow_p36

               # Set Pip repository  to point to the Neuron repository
               pip config set global.extra-index-url https://pip.repos.neuron.amazonaws.com

               #Install Neuron TensorFlow
               pip install tensorflow-neuron==1.15.5.2.1.14.0 "protobuf"

               # Optional: Install Neuron TensorFlow model server
               # If you are downgrading from newer version , please remove existing package using 'sudo dnf remove' before installing the older package
               sudo dnf versionlock delete tensorflow-model-server-neuron
               sudo dnf install tensorflow-model-server-neuron-1.15.0.2.1.14.0 -y





