<xsl:output method="xml" omit-xml-declaration="yes"/>
<xsl:strip-space elements="*"/>
<xsl:template match="*" mode="input-tree">
 <o><e k="tag"><s><xsl:value-of select="name()"/></s></e>
 <e k="attrs"><o><xsl:for-each select="@*"><e k="{name()}"><s><xsl:value-of select="."/></s></e></xsl:for-each></o></e>
 <e k="text"><s><xsl:value-of select="text()[1]"/></s></e>
 <e k="children"><a><xsl:apply-templates select="*" mode="input-tree"/></a></e></o>
</xsl:template>
<xsl:template match="o" mode="output-tree">
 <xsl:element name="{e[@k='tag']/s}"><xsl:for-each select="e[@k='attrs']/o/e"><xsl:attribute name="{@k}"><xsl:value-of select="*"/></xsl:attribute></xsl:for-each>
 <xsl:value-of select="e[@k='text']/s"/><xsl:apply-templates select="e[@k='children']/a/o" mode="output-tree"/></xsl:element>
</xsl:template>
<xsl:template name="drive"><xsl:param name="m"/>
 <xsl:choose><xsl:when test="$m/@pc=-1"><xsl:apply-templates select="$m/o/e[@k='result']/o" mode="output-tree"/></xsl:when>
 <xsl:otherwise><xsl:variable name="chunk"><xsl:call-template name="step-chunk"><xsl:with-param name="m" select="$m"/><xsl:with-param name="n" select="40"/></xsl:call-template></xsl:variable>
 <xsl:call-template name="drive"><xsl:with-param name="m" select="exsl:node-set($chunk)/m"/></xsl:call-template></xsl:otherwise></xsl:choose>
</xsl:template>
<xsl:template name="step-chunk"><xsl:param name="m"/><xsl:param name="n"/>
 <xsl:choose><xsl:when test="$m/@pc=-1 or $n=0"><xsl:copy-of select="$m"/></xsl:when>
 <xsl:otherwise><xsl:variable name="next"><xsl:call-template name="advance"><xsl:with-param name="m" select="$m"/></xsl:call-template></xsl:variable>
 <xsl:call-template name="step-chunk"><xsl:with-param name="m" select="exsl:node-set($next)/m"/><xsl:with-param name="n" select="$n - 1"/></xsl:call-template></xsl:otherwise></xsl:choose>
</xsl:template>
<xsl:template match="/"><xsl:variable name="initial"><m pc="0"><o><e k="job"><xsl:apply-templates select="/*" mode="input-tree"/></e></o></m></xsl:variable><xsl:call-template name="drive"><xsl:with-param name="m" select="exsl:node-set($initial)/m"/></xsl:call-template></xsl:template>
<!-- An unambiguous, length-prefixed value key (object entry order is irrelevant). -->
<xsl:template match="n|s|b|z" mode="key"><xsl:value-of select="concat(name(),string-length(.),':',.)"/></xsl:template>
<xsl:template match="a" mode="key">[<xsl:apply-templates select="*" mode="key"/>]</xsl:template>
<xsl:template match="o" mode="key">{<xsl:for-each select="e"><xsl:sort select="@k"/><xsl:value-of select="concat(string-length(@k),':',@k)"/><xsl:apply-templates select="*" mode="key"/></xsl:for-each>}</xsl:template>
<xsl:template name="str-cmp"><xsl:param name="s"/><xsl:param name="t"/>
 <xsl:choose><xsl:when test="$s=$t">0</xsl:when><xsl:when test="not(string-length($s))">-1</xsl:when><xsl:when test="not(string-length($t))">1</xsl:when>
 <xsl:when test="substring($s,1,1)=substring($t,1,1)"><xsl:call-template name="str-cmp"><xsl:with-param name="s" select="substring($s,2)"/><xsl:with-param name="t" select="substring($t,2)"/></xsl:call-template></xsl:when>
 <xsl:when test="string-length(substring-before($alphabet,substring($s,1,1))) &lt; string-length(substring-before($alphabet,substring($t,1,1)))">-1</xsl:when><xsl:otherwise>1</xsl:otherwise></xsl:choose>
</xsl:template>
<xsl:template name="lookup"><xsl:param name="a"/><xsl:param name="b"/><xsl:param name="def" select="$null"/>
 <xsl:variable name="ix" select="number($b) + 1 + (number($b)&lt;0) * count($a/*)"/>
 <xsl:choose><xsl:when test="$a/self::o and $a/e[@k=string($b)]"><xsl:copy-of select="$a/e[@k=string($b)]/*"/></xsl:when>
 <xsl:when test="$a/self::a and $a/*[position()=$ix]"><xsl:copy-of select="$a/*[position()=$ix]"/></xsl:when>
 <xsl:when test="$a/self::s"><s><xsl:value-of select="substring(string($a),number($b)+1+(number($b)&lt;0)*string-length($a),1)"/></s></xsl:when>
 <xsl:otherwise><xsl:copy-of select="$def"/></xsl:otherwise></xsl:choose>
</xsl:template>
<!-- Value-semantics update of a nested array/object. p contains typed path components. -->
<xsl:template name="update"><xsl:param name="old"/><xsl:param name="p"/><xsl:param name="v"/><xsl:param name="mode"/>
 <xsl:choose><xsl:when test="not($p)"><xsl:choose><xsl:when test="$mode='append'"><a><xsl:copy-of select="$old/*"/><xsl:copy-of select="$v"/></a></xsl:when><xsl:when test="$mode='delete'"/><xsl:otherwise><xsl:copy-of select="$v"/></xsl:otherwise></xsl:choose></xsl:when>
 <xsl:when test="$old/self::a"><a><xsl:variable name="ix" select="number($p[1])+1+(number($p[1])&lt;0)*count($old/*)"/>
 <xsl:for-each select="$old/*"><xsl:choose><xsl:when test="position()=$ix"><xsl:call-template name="update"><xsl:with-param name="old" select="."/><xsl:with-param name="p" select="$p[position()>1]"/><xsl:with-param name="v" select="$v"/><xsl:with-param name="mode" select="$mode"/></xsl:call-template></xsl:when><xsl:otherwise><xsl:copy-of select="."/></xsl:otherwise></xsl:choose></xsl:for-each></a></xsl:when>
 <xsl:otherwise><o><xsl:for-each select="$old/e"><xsl:choose><xsl:when test="@k=string($p[1])"><xsl:if test="count($p)>1 or $mode!='delete'"><e k="{@k}"><xsl:call-template name="update"><xsl:with-param name="old" select="*"/><xsl:with-param name="p" select="$p[position()>1]"/><xsl:with-param name="v" select="$v"/><xsl:with-param name="mode" select="$mode"/></xsl:call-template></e></xsl:if></xsl:when><xsl:otherwise><xsl:copy-of select="."/></xsl:otherwise></xsl:choose></xsl:for-each>
 <xsl:if test="not($old/e[@k=string($p[1])]) and $mode!='delete'"><e k="{$p[1]}"><xsl:call-template name="update"><xsl:with-param name="old" select="$null"/><xsl:with-param name="p" select="$p[position()>1]"/><xsl:with-param name="v" select="$v"/><xsl:with-param name="mode" select="$mode"/></xsl:call-template></e></xsl:if></o></xsl:otherwise></xsl:choose>
</xsl:template>
