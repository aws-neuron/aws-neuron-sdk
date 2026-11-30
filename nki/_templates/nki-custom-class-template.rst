{{ fullname | escape | underline}}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
   :members:

   {% block methods %}
   {% for item in methods if not item.startswith('_') %}
   {%- if loop.first %}
   .. rubric:: {{ _('Methods') }}

   .. autosummary::
      :nosignatures:
   {% endif %}
      ~{{ name }}.{{ item }}
   {%- endfor %}
   {% endblock %}

   {% block attributes %}
   {% if attributes %}
   .. rubric:: {{ _('Attributes') }}

   .. autosummary::
   {% for item in attributes %}
      ~{{ name }}.{{ item }}
   {%- endfor %}
   {% endif %}
   {% endblock %}
